#!/usr/bin/env python3
"""编码器换代端到端本地剧本（纯标准库，python3 -I 直接运行）。

剧本分六个阶段，每一步都带断言，任何不变量被破坏会直接抛错而不是静默继续：

  0. 基线：所有租户只跑 v1 旧索引
  1. 混用空间演示：v2 查询打 v1 文档，排名静默崩坏（无维度报错）
  2. 并行预热 + 文档持续写入：小批量回填、断点续跑、双写、删除两边找齐
  3. 质量门禁：门禁不过禁止切换；错误候选编码器被空间一致性门禁拦截
  4. 单租户切换：tenant-a 切 NEW_ACTIVE，tenant-b 保持旧索引，互不影响
  5. 单租户回滚：影子流量发现回归，tenant-a 一键回滚，读路由立即翻回旧索引
  6. 重新预热并下线旧索引：tenant-b 走完流程；DECOMMISSIONED 后不可再回滚
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vector_migration import (  # noqa: E402
    Coordinator,
    DocumentStore,
    VectorIndex,
    evaluate_labeled,
    get_encoder,
    reconcile,
    STATE_LEGACY,
    STATE_WARMING,
    STATE_DUAL_SHADOW,
    STATE_NEW_ACTIVE,
    STATE_DECOMMISSIONED,
)
from vector_migration.coordinator import MigrationError  # noqa: E402
from vector_migration.encoders import cosine  # noqa: E402
from demo import corpus  # noqa: E402

WIDTH = 78


def banner(title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(title)
    print("=" * WIDTH)


def sub(title: str) -> None:
    print("\n--- " + title)


def kv(label: str, value: object) -> None:
    print(f"    {label:<40} {value}")


def assert_eq(actual: object, expected: object, what: str) -> None:
    if actual != expected:
        raise AssertionError(f"{what}: 期望 {expected!r}，实际 {actual!r}")
    print(f"    ✓ {what}: {actual!r}")


def assert_true(cond: bool, what: str) -> None:
    if not cond:
        raise AssertionError(what)
    print(f"    ✓ {what}")


def build_stack(data_dir: str, new_encoder_name: str = "v2"):
    """在 data_dir 下组装主存储 + 新旧两个索引 + 协调器。"""
    v1 = get_encoder("v1")
    new_enc = get_encoder(new_encoder_name)
    store = DocumentStore(os.path.join(data_dir, "store.json"))
    old_index = VectorIndex(v1, os.path.join(data_dir, "index_v1.json"))
    new_index = VectorIndex(new_enc, os.path.join(data_dir, f"index_{new_enc.name}.json"))
    coord = Coordinator(
        store, old_index, new_index,
        state_path=os.path.join(data_dir, "migration_state.json"),
    )
    return coord, store, old_index, new_index


def seed_legacy(coord: Coordinator) -> None:
    """阶段 0：所有文档写进主存储和 v1 旧索引，新索引为空。"""
    for tenant, did, text in corpus.all_seed_docs():
        coord.upsert(tenant, did, text)
    coord.persist_all()


# ---------------------------------------------------------------------------
# 阶段 1：混用空间必然排名错误
# ---------------------------------------------------------------------------
def stage_mixed_space(store: DocumentStore, old_index: VectorIndex) -> None:
    banner("阶段 1  混用空间：新编码器的查询向量打在旧索引上")
    v1 = get_encoder("v1")
    v2 = get_encoder("v2")

    print("    两套编码器维度相同(64)、都做 L2 归一化，所以系统不会报维度错误——")
    print("    但坐标系互不相干，余弦相似度静默失效：")
    total = len(corpus.TENANT_A_LABELED)
    same_top1 = 0
    mixed_top1 = 0
    for lq in corpus.TENANT_A_LABELED:
        gold = lq.relevant_doc_ids[0]
        same = [d for d, _ in old_index.search(lq.query, tenant="tenant-a", top_k=3)]
        # 手动制造混用：用 v2 编码查询，却在 v1 文档向量上排名
        qv2 = v2.encode(lq.query)
        mixed_scored = sorted(
            (
                (cosine(qv2, vec), did)
                for did, vec in old_index._vectors.items()
                if old_index._tenants.get(did) == "tenant-a"
            ),
            key=lambda p: (-p[0], p[1]),
        )
        mixed = [d for _, d in mixed_scored[:3]]
        same_top1 += int(same[0] == gold)
        mixed_top1 += int(mixed[0] == gold)
        print(
            f"      查询 {lq.query!r:<34} 同空间首命中={same[0]:<5}"
            f" 混用空间首命中={mixed[0]:<5} 正确答案={gold}"
        )

    kv("同空间 v1/v1 Top1 命中率", f"{same_top1}/{total}")
    kv("混用空间 v2查询/v1文档 Top1 命中率", f"{mixed_top1}/{total}")
    assert_true(same_top1 == total, "同空间排名全部正确")
    assert_true(mixed_top1 < total, "混用空间排名出现错误（证明不能跨空间比较）")

    # 工程防线：把 v2 向量文件挂到 v1 索引上必须被拒绝
    sub("工程防线：索引文件头记录编码器名，错配加载直接拒绝")
    tmp_dir = tempfile.mkdtemp(prefix="guard-")
    try:
        rogue = VectorIndex(v2, os.path.join(tmp_dir, "rogue.json"))
        rogue.upsert_from_doc(store.get("a-01"))
        rogue.persist()
        try:
            VectorIndex(v1, os.path.join(tmp_dir, "rogue.json"))
            raise AssertionError("错配索引竟然加载成功")
        except ValueError as exc:
            kv("拒绝原因", str(exc))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 阶段 2：并行预热、持续写入、小批量可续跑回填、删除两边找齐
# ---------------------------------------------------------------------------
def stage_warmup(coord: Coordinator, new_index: VectorIndex) -> None:
    banner("阶段 2  并行预热：新索引回填期间文档继续写入，服务不停")

    for tenant in ("tenant-a", "tenant-b"):
        coord.start_warmup(tenant)
    coord.persist_all()
    kv("两个租户状态", {t: coord.state_of(t).state for t in ("tenant-a", "tenant-b")})

    sub("回填以小批量推进，检查点持久化（模拟进程中断后续跑）")
    rounds = 0
    for tenant in ("tenant-a", "tenant-b"):
        while True:
            done = coord.backfill_batch(tenant, batch_size=3)
            coord.persist_all()
            rounds += 1
            if done == 0:
                break
    kv("回填轮次（每轮最多 3 篇）", rounds)
    for tenant in ("tenant-a", "tenant-b"):
        kv(f"{tenant} 待追平文档数", len(coord.pending_backfill(tenant)))

    sub("预热期间持续写入：新增文档由双写路径同时进两个索引")
    for tenant, increments in [
        ("tenant-a", corpus.TENANT_A_INCREMENTS),
        ("tenant-b", corpus.TENANT_B_INCREMENTS),
    ]:
        for did, text in increments:
            coord.upsert(tenant, did, text)
    coord.persist_all()

    sub("预热期间删除：主存储写墓碑，两个物化索引同步移除")
    for tenant, did in corpus.DELETED_DOCS.items():
        coord.delete(tenant, did)
    coord.persist_all()

    sub("再跑一轮回填追平并发写入，然后全量对账")
    for tenant in ("tenant-a", "tenant-b"):
        while coord.backfill_batch(tenant, batch_size=5):
            pass
    coord.persist_all()
    for tenant in ("tenant-a", "tenant-b"):
        assert_eq(coord.pending_backfill(tenant), [], f"{tenant} 回填追平")
        report = reconcile(tenant, coord.store, new_index)
        assert_true(report["balanced"], f"{tenant} 新索引对账平衡（新增/删除两边找齐）")
        assert_true(report["tombstones_respected"], f"{tenant} 墓碑被新索引尊重")
        kv(f"{tenant} 对账", f"存活={report['live_count']} 索引={report['indexed_count']} "
            f"缺失={len(report['missing_in_index'])} 残留={len(report['resurrected_in_index'])}")

        report_old = reconcile(tenant, coord.store, coord.old_index)
        assert_true(report_old["balanced"], f"{tenant} 旧索引对账同样平衡")


# ---------------------------------------------------------------------------
# 阶段 3：质量门禁决定能不能切
# ---------------------------------------------------------------------------
def stage_gates(coord: Coordinator, new_index: VectorIndex, data_dir: str) -> None:
    banner("阶段 3  质量门禁：三层检查，不过就不许切换")

    sub("3.1 门禁未过（回填未完成）时 activate 必须被状态机拒绝")
    # 临时制造一个未完成预热的租户场景：直接在内存里把 b 退回 WARMING 并制造缺口
    ts_b = coord.state_of("tenant-b")
    saved_state, saved_processed = ts_b.state, list(ts_b.processed)
    ts_b.state = STATE_WARMING
    missing_doc = coord.store.live_docs("tenant-b")[0]
    new_index.remove(missing_doc.doc_id)
    try:
        try:
            coord.activate("tenant-b")
            raise AssertionError("门禁未过竟然允许切换")
        except MigrationError as exc:
            kv("拒绝原因", str(exc))
        report_b = evaluate_labeled(
            "tenant-b", new_index, corpus.LABELED["tenant-b"], store=coord.store,
        )
        kv("tenant-b 门禁结果", report_b.summary())
        assert_true(not report_b.passed, "门禁正确判 FAIL")
        assert_true(missing_doc.doc_id in report_b.missing_docs, "缺口被门禁识别")
    finally:
        # 恢复现场
        new_index.upsert_from_doc(missing_doc)
        ts_b.state = saved_state
        ts_b.processed = saved_processed

    sub("3.2 正常跑门禁：两个租户三层检查全部通过")
    reports = {}
    for tenant in ("tenant-a", "tenant-b"):
        report = evaluate_labeled(
            tenant, new_index, corpus.LABELED[tenant], store=coord.store
        )
        reports[tenant] = report
        print("    " + report.summary())
        assert_true(report.passed, f"{tenant} 三层门禁通过")
        coord.mark_dual_shadow(tenant)
    coord.persist_all()
    kv("当前状态", {t: coord.state_of(t).state for t in ("tenant-a", "tenant-b")})

    sub("3.3 错误候选编码器 v2-rc1：空间一致性门禁必须拦截")
    # 事故模型：rc1 灰度构建的向量被错误标记成 v2（配置/标签错误）。
    # 文件头校验被错标绕过之后，运行时"用当前编码器重算并比对 L2"是最后防线。
    import json
    rc_dir = tempfile.mkdtemp(prefix="rc1-", dir=data_dir)
    try:
        rc_coord, _, _, rc_index = build_stack(rc_dir, new_encoder_name="v2-rc1")
        seed_legacy(rc_coord)
        rc_coord.start_warmup("tenant-a")
        while rc_coord.backfill_batch("tenant-a", batch_size=5):
            pass
        rc_index.persist()

        # 把 rc1 产物的编码器标签篡改成 v2，模拟"错空间向量被挂到 v2 索引上"
        tampered = os.path.join(rc_dir, "index_tampered.json")
        with open(rc_index.path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["encoder"] = "v2"
        with open(tampered, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

        v2_index = VectorIndex(get_encoder("v2"), tampered)  # 文件头已被错标，加载不报错
        rc_report = evaluate_labeled(
            "tenant-a", v2_index, corpus.LABELED["tenant-a"], store=rc_coord.store
        )
        print("    " + rc_report.summary())
        assert_true(not rc_report.passed, "错空间索引门禁判 FAIL")
        assert_true(len(rc_report.l2_failures) > 0, "L2 重算发现物化向量不属于 v2 空间")
        kv("L2 最大误差", f"{rc_report.l2_max:.4f}（同编码器重算应为 0）")
    finally:
        shutil.rmtree(rc_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 阶段 4：单租户切换，读路由隔离
# ---------------------------------------------------------------------------
def stage_activate(coord: Coordinator) -> None:
    banner("阶段 4  单租户切换：tenant-a 切新索引，tenant-b 继续走旧索引")

    coord.activate("tenant-a")
    coord.persist_all()
    kv("tenant-a", coord.state_of("tenant-a").state)
    kv("tenant-b", coord.state_of("tenant-b").state)

    sub("读路由验证：同样的查询，两个租户走不同的向量空间")
    lq = corpus.TENANT_A_LABELED[0]
    online_a = coord.query("tenant-a", lq.query, top_k=3)
    shadow_old_a = coord.shadow_query("tenant-a", lq.query, top_k=3)
    online_b = coord.query("tenant-b", corpus.TENANT_B_LABELED[0].query, top_k=3)
    kv("tenant-a 在线结果(新索引)", [d for d, _ in online_a])
    kv("tenant-a 影子结果(旧索引)", [d for d, _ in shadow_old_a])
    kv("tenant-b 在线结果(仍为旧索引)", [d for d, _ in online_b])
    assert_eq(coord.state_of("tenant-a").state, STATE_NEW_ACTIVE, "tenant-a 已切换")
    assert_eq(coord.state_of("tenant-b").state, STATE_DUAL_SHADOW, "tenant-b 仍双影子")

    sub("切换后新增/删除仍然双写，两边继续找齐")
    coord.upsert("tenant-a", "a-15", "smartwatch fitness tracker heart rate gps review")
    coord.upsert("tenant-b", "b-13", "observability tracing metrics open telemetry")
    coord.delete("tenant-a", "a-12")
    coord.persist_all()
    for tenant in ("tenant-a", "tenant-b"):
        for index, label in [(coord.old_index, "旧索引"), (coord.new_index, "新索引")]:
            report = reconcile(tenant, coord.store, index)
            assert_true(report["balanced"], f"{tenant} {label} 对账平衡")
    assert_true(not coord.old_index.contains("a-12"), "旧索引删除生效")
    assert_true(not coord.new_index.contains("a-12"), "新索引删除生效")


# ---------------------------------------------------------------------------
# 阶段 5：线上回归 -> 单租户回滚
# ---------------------------------------------------------------------------
def stage_rollback(coord: Coordinator) -> None:
    banner("阶段 5  影子流量回归：tenant-a 一键回滚，tenant-b 不受影响")

    sub("影子比对：回归查询集上 v2 首命中偏离 v1 基线")
    baselines: list[tuple[str, list[str], list[str]]] = []
    regressions = 0
    for query in corpus.SHADOW_REGRESSION_A:
        old_top = coord.shadow_query("tenant-a", query, top_k=3)  # NEW_ACTIVE 时影子=旧索引
        new_top = coord.query("tenant-a", query, top_k=3)
        old_ids, new_ids = [d for d, _ in old_top], [d for d, _ in new_top]
        baselines.append((query, old_ids, new_ids))
        print(f"      查询 {query!r:<18} 旧索引={old_ids} 新索引={new_ids}")
        if old_ids[0] != new_ids[0]:
            regressions += 1
    assert_true(regressions > 0, "影子流量确实观测到排名回归")

    sub("执行回滚：读路由立即翻回旧索引，无需数据搬迁")
    coord.rollback("tenant-a", reason="影子流量回归查询首命中率跌破 SLO")
    coord.persist_all()
    kv("tenant-a", f"{coord.state_of('tenant-a').state}（原因：{coord.state_of('tenant-a').rollback_reason}）")
    kv("tenant-b", coord.state_of("tenant-b").state)

    for query, old_ids, _ in baselines:
        back = [d for d, _ in coord.query("tenant-a", query, top_k=3)]
        assert_eq(back, old_ids, f"回滚后 {query!r} 结果与旧索引基线逐位一致")
    assert_eq(coord.state_of("tenant-b").state, STATE_DUAL_SHADOW, "tenant-b 不受回滚影响")

    sub("回滚后新写只落旧索引；重新预热会清掉旧检查点从头追平")
    coord.upsert("tenant-a", "a-16", "tablet stylus note taking productivity review")
    assert_true(coord.old_index.contains("a-16"), "回滚态写入落旧索引")
    assert_true(not coord.new_index.contains("a-16"), "回滚态不再写新索引")
    coord.start_warmup("tenant-a")
    while coord.backfill_batch("tenant-a", batch_size=5):
        pass
    report = reconcile("tenant-a", coord.store, coord.new_index)
    assert_true(report["balanced"], "重新预热后新索引再次追平")


# ---------------------------------------------------------------------------
# 阶段 6：重新放行与旧索引下线
# ---------------------------------------------------------------------------
def stage_decommission(coord: Coordinator) -> None:
    banner("阶段 6  重新放行 tenant-a、tenant-b 完成切换，并下线旧索引")

    for tenant in ("tenant-a", "tenant-b"):
        report = evaluate_labeled(
            tenant, coord.new_index, corpus.LABELED[tenant], store=coord.store
        )
        assert_true(report.passed, f"{tenant} 重新门禁通过")
        if coord.state_of(tenant).state == STATE_WARMING:
            coord.mark_dual_shadow(tenant)
        coord.activate(tenant)
    coord.persist_all()

    sub("观察期结束下线旧索引（DECOMMISSIONED 后回滚被状态机拒绝）")
    for tenant in ("tenant-a", "tenant-b"):
        coord.decommission_old(tenant)
        assert_eq(coord.old_index.doc_ids(tenant), [], f"{tenant} 旧索引数据已清空")
        try:
            coord.rollback(tenant, reason="试探性回滚")
            raise AssertionError("下线后竟然还能回滚")
        except MigrationError as exc:
            kv(f"{tenant} 回滚请求被拒绝", str(exc))

    sub("下线后查询仍由新索引正确服务")
    for tenant, lqs in corpus.LABELED.items():
        top = coord.query(tenant, lqs[0].query, top_k=1)
        assert_eq(top[0][0], lqs[0].relevant_doc_ids[0], f"{tenant} 新索引服务正确")

    coord.persist_all()
    banner("最终状态")
    for tenant in ("tenant-a", "tenant-b"):
        kv(tenant, coord.state_of(tenant).state)
    kv("主存储存活文档数", len(coord.store.live_docs()))
    kv("旧索引总文档数", coord.old_index.size())
    kv("新索引总文档数", coord.new_index.size())


def main() -> None:
    data_dir = tempfile.mkdtemp(prefix="vector-migration-demo-")
    print(f"数据目录（含全部 JSON 落盘文件）: {data_dir}")
    try:
        coord, store, old_index, new_index = build_stack(data_dir)

        banner("阶段 0  基线：全量历史数据只在 v1 旧索引中服务")
        seed_legacy(coord)
        kv("主存储文档数", len(store.live_docs()))
        kv("旧索引 v1 文档数", old_index.size())
        kv("新索引 v2 文档数", new_index.size())
        for tenant in ("tenant-a", "tenant-b"):
            assert_eq(coord.state_of(tenant).state, STATE_LEGACY, f"{tenant} 初始状态")

        stage_mixed_space(store, old_index)
        stage_warmup(coord, new_index)
        stage_gates(coord, new_index, data_dir)
        stage_activate(coord)
        stage_rollback(coord)
        stage_decommission(coord)

        banner("全部断言通过：换代流程可复现、可回滚、可下线")
        print(f"（落盘数据保留在 {data_dir}，可自行检查 JSON；删除目录即清理）")
    except Exception:
        print(f"\n剧本失败，现场保留在: {data_dir}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
