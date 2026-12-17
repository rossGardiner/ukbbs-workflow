import torch
from torch import nn


class IncidentAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, node, edges, present):
        # node: [N,D], edges: [N,K,D], present: [N,K]
        safe = present.clone()
        empty = ~safe.any(dim=1)
        safe[:, 0] |= empty
        msg = self.attn(
            node[:, None, :], edges, edges, key_padding_mask=~safe, need_weights=False
        )[0][:, 0, :]
        msg = msg.masked_fill(empty[:, None], 0.0)
        return self.norm(node + msg)


class GraphLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.t_attn = IncidentAttention(d, heads)
        self.c_attn = IncidentAttention(d, heads)

    def forward(self, t, c, e, present):
        B, T, C, D = e.shape
        z = torch.cat(
            (
                e,
                t[:, :, None, :].expand(-1, -1, C, -1),
                c[:, None, :, :].expand(-1, T, -1, -1),
            ),
            dim=-1,
        )
        e = self.norm(e + self.edge(z)).masked_fill(~present[..., None], 0.0)
        t_new = self.t_attn(
            t.reshape(B * T, D), e.reshape(B * T, C, D), present.reshape(B * T, C)
        ).reshape(B, T, D)
        c_new = self.c_attn(
            c.reshape(B * C, D),
            e.transpose(1, 2).reshape(B * C, T, D),
            present.transpose(1, 2).reshape(B * C, T),
        ).reshape(B, C, D)
        return t_new, c_new, e


class SiteGraph(nn.Module):
    def __init__(
        self,
        context,
        horizon,
        channel_ids,
        static_dim,
        d,
        heads,
        layers,
        sites_per_graph,
        n_variable_types,
    ):
        super().__init__()
        self.context, self.horizon = context, horizon
        self.sites_per_graph = sites_per_graph
        self.register_buffer("channel_ids", torch.tensor(channel_ids, dtype=torch.long))
        per_site = len(channel_ids) // sites_per_graph
        assert len(channel_ids) == sites_per_graph * per_site
        self.register_buffer(
            "bird_channels", torch.arange(0, len(channel_ids), per_site)
        )
        self.register_buffer(
            "site_slots", torch.arange(sites_per_graph).repeat_interleave(per_site)
        )
        self.time_embed = nn.Embedding(context + horizon, d)
        self.channel_embed = nn.Embedding(n_variable_types, d)
        # A shared slot identity links the variables from each site, not a spatial embedding.
        self.site_embed = (
            nn.Embedding(sites_per_graph, d) if sites_per_graph > 1 else None
        )
        self.value_embed = nn.Linear(2, d)
        self.static_proj = nn.Linear(static_dim, d) if static_dim else None
        self.blocks = nn.ModuleList(GraphLayer(d, heads) for _ in range(layers))
        self.readout = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, values, present, static):
        B, T, C = values.shape
        t = self.time_embed(torch.arange(T, device=values.device))[None, :, :].expand(
            B, -1, -1
        )
        c = self.channel_embed(self.channel_ids)
        if self.site_embed is not None:
            c = c + self.site_embed(self.site_slots)
        c = c[None, :, :].expand(B, -1, -1)
        if self.static_proj is not None:
            # The projection is shared across sites, applied to their own bird channel only.
            delta = torch.zeros_like(c)
            delta[:, self.bird_channels, :] = self.static_proj(static)
            c = c + delta
        query = torch.zeros_like(present)
        query[:, self.context :, self.bird_channels] = present[
            :, self.context :, self.bird_channels
        ]
        e = self.value_embed(
            torch.stack((values, query.to(values.dtype)), dim=-1)
        ).masked_fill(~present[..., None], 0.0)
        for layer in self.blocks:
            t, c, e = layer(t, c, e, present)
        q = torch.cat(
            (
                e[:, self.context :, self.bird_channels, :],
                t[:, self.context :, None, :].expand(-1, -1, self.sites_per_graph, -1),
                c[:, None, self.bird_channels, :].expand(-1, self.horizon, -1, -1),
            ),
            dim=-1,
        )
        return self.readout(q).squeeze(-1).transpose(1, 2)
