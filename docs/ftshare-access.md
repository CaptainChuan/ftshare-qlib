# FtShare access and key handling

本文说明如何把“公开适配器”与“用户自己的 FtShare 数据访问”分开。项目默认离线，不替用户开户、不代管 Key、不代理请求。

## 推荐路径

1. 先在本地隔离环境运行 `python -m pytest -q`，确认开发者 mock/fixture 测试不需要网络和 Key。
2. 需要真实数据时，用户自行通过 FtShare 官方渠道注册并创建自己的 Key。维护者不会收集、托管、记录或转发该 Key。
3. 将 Key 只放入当前用户环境变量 `FTSHARE_API_KEY`，不要写进 JSON、命令参数、仓库、截图、日志或报告。
4. 使用用户自己选择的 workspace；直接调用 `fetch` 子命令时即表示显式取数，使用完整 `run` 流程时必须添加 `--fetch`，否则不应偷偷访问网络。
5. 取数完成后在本地做数据目录和秘密扫描，再决定是否分享不含原始数据的代码级问题描述。

如需真实 FtShare 数据，可使用 **[CaptainChuan 的个人邀请链接](https://ftai.chat/invite?referral=GPGMXXJHZJ)**。该链接是维护者个人邀请，**不是** FtShare 或 Qlib 的官方推荐、合作或背书；权益和活动以 FtShare 当时有效的官方规则为准。也可以完全绕过该链接，直接走 FtShare 官方渠道。

## Key boundary

```text
user shell / secret manager
          │ FTSHARE_API_KEY
          ▼
local adapter process ── explicit fetch / run --fetch ──> FTShare API
          │
          ├─ no key in config/manifest/report
          └─ no hosted proxy, telemetry or credential service
```

如果环境变量为空，离线测试仍应可运行；真实取数应清楚失败，而不是用假数据伪装成功。不要把 Key 放进 `paths`、`workspace`、Git remote、CI 日志或 issue 内容。

## Data-rights reminder

Qlib 和 FtShare Python SDK 的 MIT 许可不等于 FtShare 行情数据可以任意再分发。下载后的行情、原始响应、PIT/OLE 文件、模型和回测输出由用户按 FtShare 当时条款及其他适用权利自行保管和使用。本仓只提供自有适配代码与公开文档，不打包数据。

## Wording discipline

公开文档可以说明“如何配置并尝试取数”，不能把未核验的首次有效取数、后台归因、服务端稳定性或策略收益写成已验证事实。若 CLI/打包入口变化，先以 `cli.py`、`pyproject.toml` 和 `--help` 的实际结果更新文档，再给出安装成功表述。
