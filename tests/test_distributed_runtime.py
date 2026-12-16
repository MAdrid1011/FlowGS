"""CPU regression tests for the actual wire format, scheduler and K-view statistics."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import run_cluster_distributed as rt
from benchmarks.export_golden_csvs import export_traces
from flowgs.metrics import concurrent_summary
from flowgs.routing import attach_far_counts, predict_far_counts, split_far_counts


def local_counts(rank, n):
    owners = np.repeat(np.arange(n, dtype=np.int32), 20)
    owner = torch.from_numpy(owners).long()
    tiles = torch.where(owner == rank)[0].repeat_interleave(1024 if rank == 0 else 64)
    if rank:
        tiles = torch.cat((torch.zeros(128, dtype=torch.long), tiles))
    ids = torch.arange(len(tiles))
    pv = dict(m2d=torch.stack((16 * tiles + 8, torch.full_like(tiles, 8)), dim=1).float(),
              radii=torch.ones((len(tiles), 2), dtype=torch.int32), tw=len(owner), th_n=1)
    counts = predict_far_counts(ids, tiles, torch.full_like(ids, rank), torch.full_like(ids, 2),
                                torch.arange(n), owner, pv, n, 2, 4, "amortized")
    buffers = [torch.full((48,), rank, dtype=torch.uint8) if i != rank else torch.empty(0, dtype=torch.uint8)
               for i in range(n)]
    return owners, counts, buffers


def gloo_worker(rank, n, filename):
    dist.init_process_group("gloo", init_method="file://" + filename, rank=rank, world_size=n,
                            timeout=timedelta(seconds=45))
    try:
        owners, counts, buffers = local_counts(rank, n)
        work, recv, lengths, sent = rt.start_stage0_splats(buffers, counts, owners, rank)
        work.wait()
        raw, forecast = split_far_counts(recv, lengths, counts, owners, rank)
        assert sent == 4 * 20 * (n - 1)
        assert raw.tolist() == [s for s in range(n) if s != rank for _ in range(48)]
        assert forecast[1].sum() == (n - 1 if rank == 0 else 0)
        t = torch.ones(len(owners))
        t[5] = 0
        # Verify exact O(log N) tree_allreduce_sum parity against standard dist.all_reduce(SUM)
        probe_tree = torch.arange(32, dtype=torch.int32) + rank * 7
        probe_ref = probe_tree.clone()
        hops = rt.tree_allreduce_sum(probe_tree, rank, n)
        dist.all_reduce(probe_ref, op=dist.ReduceOp.SUM)
        assert torch.equal(probe_tree, probe_ref) and hops <= 2 * int(np.ceil(np.log2(max(2, n))))
        sync, packet = rt.launch_route(rank, n, owners, t, t * 20000, t * 100,
                                       forecast, 0.5, 10, 0.05, 0.25, 20)
        sync.wait()
        skip, far, moved, k, advertised = rt.resolve_route(packet, owners, n, 0.05, True, 20, 10)
        assert skip[5] and k == advertised == 1 and moved[0] and far[0] != 0

        class Merge:
            def launch_associative_merge(self, h, w, tw, ids, data, state, rgb):
                assert rank == 0 and ids.tolist() == [0]
                assert data.dtype == dtype and (data == expected).all()
                rgb.fill_(1)

        for dtype in (torch.float16, torch.float32):
            expected = torch.tensor(0.234567, dtype=dtype)
            state = torch.full((16, 16 * len(owners), 4), .234567)
            rgb = torch.zeros_like(state[..., :3])
            sent, payload = rt.return_far_tiles(Merge(), state, rgb, len(owners), owners, far, rank,
                                                n, dtype, None)
            assert payload == (1024 * dtype.itemsize if rank == far[0] else 0)
            assert sent == (payload + 8 if payload else 0)
            assert bool(rgb.any()) == (rank == 0)
    finally:
        dist.destroy_process_group()


class RuntimeTests(unittest.TestCase):
    def test_gloo(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(gloo_worker, args=(3, str(Path(tmp) / "gloo")), nprocs=3)

    def test_route_sizes(self):
        for n in (2, 4, 8, 16, 32):
            inputs = [local_counts(r, n) for r in range(n)]
            owners = inputs[0][0]
            sent = [attach_far_counts(buf, c, owners, r)[0] for r, (_, c, buf) in enumerate(inputs)]
            packets = []
            t = np.ones(len(owners))
            for r, (_, c, _) in enumerate(inputs):
                pieces = [row[r] for row in sent]
                raw, (rs, rp, rx) = split_far_counts(torch.cat(pieces), list(map(len, pieces)), c, owners, r)
                self.assertEqual(raw.numel(), 48 * (n - 1))
                self.assertEqual(rp.sum(), n - 1 if r == 0 else 0)
                self.assertEqual(rx.sum(), 0)
                packets.append(rt.pack_stage0_sync_compact(r, n, len(t), owners, t, t * 20000, t * 100,
                                                         rs, rp, .5, 8.65, .05, .25, 20, rx_splats=rx))
            packet = torch.stack(packets).sum(0, dtype=torch.int32)
            _, _, moved, count, advertised = rt.resolve_route(packet, owners, n, .05, True, 20, 10)
            self.assertEqual((advertised, count, bool(moved[0])), (1, 1, True))

    def test_no_phantom_patch_across_stages(self):
        tiles = torch.zeros(60, dtype=torch.long)
        pv = dict(tw=2, th_n=1, m2d=torch.full((60, 2), 8.), radii=torch.ones((60, 2)))
        c = predict_far_counts(torch.arange(60), tiles, tiles, torch.arange(60) % 2 + 2, torch.arange(2),
                               torch.tensor([1, 0]), pv, 2, 2, 4, "amortized")
        self.assertEqual(c.tolist(), [[60, 0], [0, 0]])

    def test_complete_fallback_and_partial_core(self):
        for count in (44, 100):
            owners = torch.tensor([2, 2, 2, 0, 1, 3])
            batches = []
            for rank in (0, 1):
                dep = 1 + rank * (0.2 if count == 44 else 0.6) + torch.arange(count) * 0.01
                radii = torch.ones((count, 2), dtype=torch.int32)
                ids = torch.arange(count)
                tiles = torch.ones_like(ids)
                if rank == 0:
                    wide = 32 if count == 44 else 99
                    radii[wide, 0] = 16
                    ids = torch.cat((ids[wide:wide + 1], ids, ids[wide:wide + 1]))
                    tiles = torch.cat((torch.tensor([0]), tiles, torch.tensor([2])))
                args = dict(fid=ids, itiles=tiles, g_shard=torch.full_like(ids, rank),
                            shard_to_node=torch.arange(4), tile_owner=owners, depths=dep,
                            ntiles=6, num_nodes=4, mode="amortized", m2d=torch.tensor([[24., 8.]]).repeat(count, 1),
                            radii=radii, tw=6, th=1)
                batches.append(args)
            intervals = tuple(torch.cat(v) for v in zip(*(rt.extract_candidate_depth_intervals(**a) for a in batches)))
            for rank, a in enumerate(batches):
                sel = rt.select_hybrid_representation(**a, global_intervals=intervals)
                core = sel["isect_in_core_patch"]
                self.assertEqual(bool(core.any()), count == 100)
                col = torch.arange(count).float()[:, None].expand(-1, 3)
                sent, _ = rt.pack_splat_stream_pinned(
                    4, rank, 6, a["fid"], a["itiles"], a["g_shard"], core, sel["is_remote"],
                    sel["isect_is_fallback"], owners, a["m2d"], col, col, torch.ones(count), a["depths"], None)
                dev = torch.device("cpu")
                _, _, c, _, _, bbox, tag = rt.unpack_splats_gpu(sent[2], dev, None)
                mask = rt.build_bitpacked_patch_mask(a["itiles"][core], a["g_shard"][core], 6, 4, dev) if core.any() else None
                tiles, tokens = rt.expand_remote_splats_with_dedup(bbox, tag, owners, 2, 6, 6, 4, mask, 0)
                represented = torch.cat((tiles * count + c[tokens.long(), 0].long(),
                                         a["itiles"][core] * count + a["fid"][core]))
                expected = a["itiles"] * count + a["fid"]
                self.assertEqual(sorted(represented.tolist()), sorted(expected.tolist()))

    def test_skip_and_raw_patch_holes(self):
        bbox = torch.tensor([2 << 8], dtype=torch.int32)
        owner = torch.zeros(3, dtype=torch.long)
        tag = torch.tensor([9], dtype=torch.int32)
        mask = rt.build_bitpacked_patch_mask(torch.tensor([1]), tag, 3, 10, owner.device)
        for m, alive in [(mask, None), (None, torch.tensor([True, False, True]))]:
            t, _ = rt.expand_remote_splats_with_dedup(bbox, tag, owner, 0, 3, 3, 10, m, 0, alive)
            self.assertEqual(t.tolist(), [0, 2])

    def test_empty_owner_and_disabled_budget(self):
        owners = np.zeros(8, dtype=np.int32)
        t = np.ones(8)
        t[7] = 0
        packets = [rt.pack_stage0_sync_compact(rank, 2, len(t), owners, t, t, t, t, t,
                                              .5, 8.65, 0, .25, 20) for rank in range(2)]
        packet = torch.stack(packets).sum(0, dtype=torch.int32)
        skip, _, moved, count, advertised = rt.resolve_route(packet, owners, 2, 0, True, 20, 10)
        self.assertTrue(skip[7])
        self.assertEqual((advertised, count, moved.any()), (0, 0, False))

    def test_latency_populations(self):
        batches = [[dict(completion_ms=x, view_idx=i) for i, x in enumerate(row)]
                   for row in [[1., 4., 8.], [2., 5., 12.]]]
        rec = concurrent_summary(batches)
        self.assertEqual((rec["num_requests"], rec["unique_views"]), (6, 3))
        for p in (95, 99):
            self.assertEqual(rec[f"req_p{p}_ms"], np.percentile([1, 4, 8, 2, 5, 12], p))
            self.assertEqual(rec[f"batch_p{p}_ms"], np.percentile([8, 12], p))

        rec["partition_policy"] = "hybrid2d"
        d = {"scenes": {"tiny": {"concurrent": {"flowgs": rec}, "views": []}}}
        with tempfile.TemporaryDirectory() as tmp:
            export_traces(d, Path(tmp))
            self.assertIn("flowgs", (Path(tmp) / "concurrent_latency.csv").read_text())
            rec["req_p99_ms"] = 0.
            with self.assertRaisesRegex(ValueError, "req_p99_ms"):
                export_traces(d, Path(tmp))


    def test_splat_only_fast_path(self):
        import flowgs.amortized_selector as sel_mod
        orig_amort = sel_mod._compute_amort_unit
        def _fail(*args, **kwargs):
            raise AssertionError("splat_only must bypass amortization and grouping")
        sel_mod._compute_amort_unit = _fail
        try:
            out = sel_mod.select_hybrid_representation(
                torch.arange(16), torch.arange(16) % 4, torch.zeros(16, dtype=torch.long),
                torch.arange(2), torch.tensor([0, 0, 1, 1]), ntiles=4, num_nodes=2, mode="splat_only",
            )
            self.assertFalse(bool(out["isect_in_core_patch"].any()))
            self.assertEqual(int(out["is_remote"].sum()), 8)
            self.assertEqual(out["patch_group_ids"].numel(), 0)
        finally:
            sel_mod._compute_amort_unit = orig_amort

    def test_patch_first_vs_agnostic_controlled(self):
        owners = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        t = np.ones(8)
        cyc = np.array([20000.0] * 8)
        tok = np.array([100.0] * 8)
        rs = np.array([400.0, 20.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        rp = np.array([0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        rx = np.array([400.0, 20.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        pkt_pf = sum(rt.pack_stage0_sync_compact(r, 2, 8, owners, t, cyc, tok, rs, rp, 0.5, 8.65, 0.25, 0.25, 20.0, rx_splats=rx, patch_first=True) for r in range(2))
        pkt_ag = sum(rt.pack_stage0_sync_compact(r, 2, 8, owners, t, cyc, tok, rs, rp, 0.5, 8.65, 0.25, 0.25, 20.0, rx_splats=rx, patch_first=False) for r in range(2))
        _, g_pf, x_pf, p_pf, _ = rt.unpack_stage0_sync_compact(pkt_pf, 2, 8, owners, 0.25)
        _, g_ag, x_ag, _, _ = rt.unpack_stage0_sync_compact(pkt_ag, 2, 8, owners, 0.25)
        self.assertEqual(int(p_pf[1]), 6)
        self.assertAlmostEqual(float(x_pf.sum()), float(x_ag.sum()), places=3)
        self.assertAlmostEqual(float(g_pf.sum()), float(g_ag.sum()), places=3)

    def test_per_stage_sync_blocks_cross_stage_peak_violation(self):
        # 2 far stages (Stage 2 and Stage 3), 3 nodes (4 tiles each).
        # Node 0 is the dominant Stage-2 bottleneck (tile 0 heavy in Stage 2 and moderate in Stage 3).
        # Node 1 is completely idle in Stage 2 (lowest aggregate load!) but ALREADY at peak in Stage 3.
        # Node 2 has headroom across BOTH Stage 2 and Stage 3.
        # Per-stage sync MUST route tile 0 to Node 2 (preserving Stage-3 peak), NOT Node 1!
        owners = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int32)
        t = np.ones(12)
        cyc = np.full(12, 10000.0)
        tok = np.full(12, 100.0)
        rs = np.zeros((12, 2), dtype=np.float64)
        rp = np.zeros((12, 2), dtype=np.float64)
        # Node 0: dominant Stage-2 straggler (tile 0 = 1800 splats + 8 patches in Stg 2, 800 + 4 patches in Stg 3)
        rs[0] = [1800.0, 800.0]; rp[0] = [8.0, 4.0]
        rs[1:4, 0] = 1200.0; rs[1:4, 1] = 100.0
        # Node 1: nearly empty in Stage 2 (10 each) so aggregate load is lowest,
        #         but ALREADY the Stage-3 peak (500 each -> 2000 total in Stg 3)!
        rs[4:8, 0] = 10.0; rs[4:8, 1] = 500.0
        # Node 2: moderate in Stage 2 (450 each) and light in Stage 3 (100 each) -> higher aggregate than Node 1,
        #         but safe in BOTH Stage 2 and Stage 3!
        rs[8:12, 0] = 450.0; rs[8:12, 1] = 100.0

        pkts = [
            rt.pack_stage0_sync_compact(
                r, 3, 12, owners, t, cyc, tok, rs, rp, 1.0, 8.65, 0.25, 0.25, 20.0,
                rx_splats=rs, patch_first=True,
            )
            for r in range(3)
        ]
        pkt = torch.stack(pkts).sum(0, dtype=torch.int32)
        skip, far, moved, n_mig, n_adv = rt.resolve_route(pkt, owners, 3, 0.25, True, 20.0, 10.0, n_far=2)
        self.assertFalse(bool(skip.any()))
        self.assertGreaterEqual(n_adv, 1)
        self.assertEqual(n_mig, 1)
        self.assertTrue(bool(moved[0]))
        # Tile 0 MUST migrate to Node 2 (safe across both far stages), NOT Node 1 (Stage-3 peak)!
        self.assertEqual(int(far[0]), 2)
        # Contrast: aggregate 1-stage sync ignores Node 1's Stage-3 peak and routes tile 0 to Node 1.
        pkts_agg = [
            rt.pack_stage0_sync_compact(
                r, 3, 12, owners, t, cyc, tok, rs.sum(axis=1), rp.sum(axis=1), 1.0, 8.65, 0.25, 0.25, 20.0,
                rx_splats=rs.sum(axis=1), patch_first=True,
            )
            for r in range(3)
        ]
        pkt_agg = torch.stack(pkts_agg).sum(0, dtype=torch.int32)
        _, far_agg, _, n_mig_agg, _ = rt.resolve_route(pkt_agg, owners, 3, 0.25, True, 20.0, 10.0, n_far=1)
        self.assertEqual(n_mig_agg, 1)
        self.assertEqual(int(far_agg[0]), 1)


if __name__ == "__main__":
    unittest.main()
