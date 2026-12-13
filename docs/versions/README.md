# Mini-Mooncake 版本记录

| 阶段 | 部署与请求 | 改动与验收状态 |
|---|---|---|
| [M0 · 单卡流式基线](M0.md) | 1 卡，有 HTTP，多请求 | 在线输出与离线推理逐 token 对拍，GPU 验收通过 |
| [M1 · 单卡 KV 交接](M1.md) | 1 卡，本地脚本，一次一个请求 | 在同一 KV 池导出并导入不同物理页，GPU 验收通过 |
| [M2 · 双卡 PD 分离](roadmap.md#m2-双卡-pd-分离) | 2 卡，本地脚本，一次一个请求 | 将 M1 的 KV 交接移到两张卡，待实现 |
| [M3 · 双卡在线并发](roadmap.md#m3-双卡在线并发) | 2 卡，有 HTTP，多请求并发 | 接回 M0 接口，验证 P/D 独立组批，待实现 |
| [M4 · 四卡性能对比](roadmap.md#m4-四卡性能对比) | 单机最多 4 卡 | 对比等卡数整合式推理和 PD 分离，待实现 |

P（Prefill）处理 prompt，产出 prompt KV 和首个生成 token。D（Decode）导入 prompt KV，以首个生成 token 为输入继续生成。M1 验证交接语义，M2 验证跨卡搬运，M3 验证在线并发。原始证据统一保存在 [evidence](../../evidence)。
