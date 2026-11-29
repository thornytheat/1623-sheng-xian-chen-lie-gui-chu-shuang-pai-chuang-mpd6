# 服务接口

`GET /api/plan?capacity=14` 返回默认快照下的完整方案。`POST /api/plan` 支持提交本地记录，`packet` 内仅含 `observations` 和 `outcomes` 列表。

`GET /api/summary` 返回简读版。`GET /api/decisions/<case_id>` 回读对应测量与标准化特征。`GET /api/compare?capacity=14&against=0` 显示两档额度的逐单状态变更。

以下模块证据可通过 `/api/modules/` 下的相同名称访问。

- `cabinet_telemetry`
- `coil_condition`
- `recovery_neighbors`
- `fridge_replay`
- `store_regimes`
- `trade_windows`

`GET /api/decisions.csv` 导出本次候选。`POST /api/releases` 接受规划请求的原参数及 `expected_generation`、`run_id`。重试同一个运行标识返回原版本，试图用过期版本登记其他方案返回 409。

回放证据（`fridge_replay` 模块）中的 `estimator_selection` 给出每个门店组当班选中的估法（`trained`/`incumbent`）、独立回放低估笔数、平均误差与未换法原因；方案顶层的 `manual_estimator_groups` 列出两套估法均低估过半、整组转人工且不占工位的组，逐单证据的 `selected_estimator` 标注该单排窗实际采用的估法。
