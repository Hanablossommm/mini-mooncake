# Mini Mooncake M0

各阶段的代码改动、验收命令与实测结果见 [版本记录](docs/versions/README.md)。

M0 使用一张可见 CUDA GPU、贪心解码（`temperature=0`）和 eager 模式。在线与离线验收使用相同模型、配置、请求顺序和批次边界。M0 关闭前缀缓存，使重复请求的预填充形状一致。原离线入口仍支持非零温度采样。

## 单卡验收

在已装好 PyTorch、Triton 和兼容 FlashAttention 的 Linux CUDA 环境中，把 [m0.example.json](m0.example.json) 的 `model` 改为本地 Qwen3 模型目录，再执行以下命令。配置中的相对模型路径以运行命令时的工作目录为准。

```sh
python -m pip install -e .
CUDA_VISIBLE_DEVICES=0 python -m nanovllm.m0_verify m0.example.json evidence/m0-gpu
```

验收先调用离线 `LLM.generate`，再让两个 HTTP 客户端并发提交同一批请求。每个批次包含 EOS 停止、`max_tokens=1` 和多 token 请求。验收逐请求比较完整 token ID 序列与结束原因，并检查客户端首 token 延迟和相邻 token 间隔。EOS 用例必须实际生成 tokenizer 的 EOS。可用 `--eos-prompt` 指定适合模型的简短指令。

输出目录必须是新目录。验收保存环境和源码摘要、配置、分片输入、实际输入 token ID、离线输出、两个客户端的原始 token 事件和最终结论。失败时已写出的证据会保留，进程返回非零退出码。

## 在线接口

```sh
CUDA_VISIBLE_DEVICES=0 python -m nanovllm.m0_server m0.example.json
python -m nanovllm.m0_client input.ndjson tokens.ndjson
```

`POST /generate` 接收 `application/x-ndjson`，支持 HTTP chunked 上传。以下是一个两请求批次。客户端可用 `-` 从 stdin 持续读取输入。

```jsonl
{"id":"a","text":"The capital of "}
{"id":"b","text":"Continue: 1, 2, 3,"}
{"id":"a","text":"France is"}
{"id":"a","end":true,"max_tokens":1,"ignore_eos":true}
{"id":"b","end":true,"max_tokens":8}
```

每个 ID 可多次提交同一种分片形态（`text` 或 `token_ids`），最后提交一条 `end`。服务器拼接文本后统一分词，在 HTTP 请求体结束并验证全批后开始推理。批内请求按首次出现的顺序提交给调度器并逐 token 返回。不同 HTTP 批次可以同时上传，GPU 按批执行以保持批次形状。每批应符合配置中的请求数量、上下文长度和 KV 容量。

响应每行包含 `id`、从 0 开始的 `index`、`token_id` 和 `finish_reason`（`null`、`eos` 或 `length`）。终止 token 也包含在输出中。客户端同步记录单调时钟的 `received_ns`，首 token 的 `ttft_ns` 从开始发送 HTTP 请求算起，包含上传和排队。后续 token 的 `inter_token_ns` 以同一请求上一次在客户端读到 token 的时间为基准。

CPU 协议测试可用 `python -m unittest discover -s tests` 运行。

## M1 单卡 KV 交接

M1 在单张 GPU 上用本地脚本一次运行一个请求。Prefill 后打包 prompt 的有效 KV，
按逻辑页序导入同一 KV 池的另一组物理页，再从首 token 进入 decode。
达到 EOS 或生成上限的首 token 直接结束请求。M1 使用和 M0 相同的 eager、贪心解码和关闭前缀缓存配置。

沿用已填入本地 Qwen3 模型路径的 M0 配置。上下文上限至少为 260，以覆盖 257 token prompt 和后续 decode。

```sh
CUDA_VISIBLE_DEVICES=0 python -m nanovllm.m1_verify m0.example.json evidence/m1-gpu
```

输出目录必须是新目录。脚本用相同输入逐请求比较整合式推理和 KV 交接后的
完整 token IDs 与结束原因，检查有效 KV 逐元素一致、目的页与源页分离、跨页
写入和页回收。验收覆盖 255、256、257 token 的 prompt、单 token 终止及 EOS。
输出包含配置、源文件摘要、各用例的页表、拷贝字节数和对拍结果。
