# Runtime benchmark

On this laptop, llama.cpp generated **3.52 tokens per second** with Qwen3.8-27B.
Basalt can’t run on the RTX 3060, and I checked Strata’s storage plans without
loading a model. The [Basalt and Strata comparison](#basalt-versus-strata-on-blackwell)
at the end is a plan for a Blackwell machine that I haven’t run.

The December 6, 2026 laptop run used a Core i7-12700H, an RTX 3060 Laptop GPU with 6 GiB VRAM and CUDA compute capability 8.6, and roughly 14 GiB of usable system RAM. The model loaded from a USB hard drive. The server reported 30 of 65 layers offloaded, and `nvidia-smi` showed 4,256 MiB allocated to it at readiness. All eight unit tests passed, and the two follow-ups produced 30 and 15 live responses. [Retrieval results](../README.md#follow-up-experiments)

## Laptop output speed

| llama-bench test | Mean tokens/s | Standard deviation | Measured trials |
| --- | ---: | ---: | ---: |
| Generate 128 tokens | 3.52 | 0.10 | 3 |
| Process a 512-token prompt | 146.38 | 0.95 | 3 |

The two measurements use llama.cpp `b12756`, 30 GPU layers, six CPU threads, and batch and microbatch sizes of 128. The published JSON preserves the benchmark fields and measurements and uses the model filename without the local drive path. [Raw benchmark JSON](../results/llama-bench-30gpu.json)

Use the same 7.63 GB Qwen3.8-27B `UD-IQ2_XS` GGUF and CUDA-enabled llama.cpp build `b12756` as the retrieval pilot. Verify the model against the pinned checksum and confirm CUDA detects the GPU. Budget at least 6 GiB available system RAM and 5 GiB free VRAM to start with 30 layers offloaded. Model storage can stay on the external drive. [Model and CUDA setup](https://github.com/igoldin670/PrefDisco#run-on-linux)

Run the [retrieval experiments](../README.md#run-it-locally) with `llama-server` running. After the health check succeeds, send one short request before the experiments. From this repo's root, use the same client and prompt settings as the pilot.

```bash
python3 - <<'PY'
from pilot import chat_client, payload_for

client = chat_client("http://127.0.0.1:9931/v1")
request = payload_for("Qwen3.8-27B", "Reply with only OK.")
request["max_tokens"] = 16
answer = client(request)["choices"][0]["message"]["content"].strip()
assert answer == "OK", repr(answer)
print(answer)
PY
```

Stop `llama-server` before testing output speed so both processes do not compete for GPU memory. Use the `llama-bench` binary from the same CUDA release.

```bash
MODEL_FILE='/path/to/Qwen3.8-27B-UD-IQ2_XS.gguf'
llama-bench --list-devices
mkdir -p runs
(
  set -o noclobber
  test -r "$MODEL_FILE" && llama-bench -m "$MODEL_FILE" -ngl 30 \
    -b 128 -ub 128 -t 6 -p 512 -n 128 -r 3 -o json \
    > runs/llama-bench-30gpu.json
)
```

The benchmark warms up and runs each test three times. Read `avg_ts` and `stddev_ts` from the JSON. The row with `n_prompt=0` and `n_gen=128` measures output generation. The row with `n_prompt=512` and `n_gen=0` measures prompt processing. The generation test is synthetic, so its speed describes that workload. [llama-bench documentation](https://github.com/ggml-org/llama.cpp/blob/b12756/tools/llama-bench/README.md)

## Basalt compatibility check

CMake 4.2.3 evaluated the isolated upstream [Basalt v0.6.2 target check](https://github.com/jesdga95/basalt/blob/v0.6.2/cmake/target_arch.cmake). It rejected the RTX 3060's compute capability 8.6. A control input of 12.0 passed the same configuration check. Basalt's main kernels require Blackwell instructions, so the laptop test ended at configuration. [Supported platforms](https://github.com/jesdga95/basalt/blob/v0.6.2/docs/platforms.md)

```text
CMAKE_CUDA_ARCHITECTURES is '86': basalt builds for one compute capability,
12.0 or 12.1 (peer-arch kernels are compiled separately)
```

## Strata compatibility check

Ran both plans with the terminal package from Strata v0.2.25, control version 0.1.73. Set `MODEL_DIR` to the directory where the files would go so the plan checks that drive. [Strata release](https://github.com/Niko1221/Strata/releases/tag/v0.2.25)

```bash
MODEL_DIR='/path/to/model-drive/strata-models'
strata launch --plan --family inkling-2-mini --model SQ-10 --context 4096 --data-dir "$MODEL_DIR"
strata launch --plan --family qwen --model q2_0 --context 4096 --data-dir "$MODEL_DIR"
```

The first check on December 4 targeted the internal Linux drive.

| 4K plan | Estimated model and companion downloads | Estimated free space needed | Space reported free |
| --- | ---: | ---: | ---: |
| Inkling-2-Mini SQ-10 | 11.1 GB | About 20 GB | 9 GB |
| Qwen3.8-Flash-Next Q2_0 | 68.5 GB | About 74 GB | 9 GB |

On December 6, both plans reported 1,098 GB free on the connected USB hard drive. The SQ-10 plan cleared the storage check. The Flash-Next plan still warned that it may run slowly. The planner checked space without loading either model.

The model and companion download estimates exclude the separately downloaded GPU engine. SQ-10's model file is 10.5 GB and the guide lists it for 4–8 GB hybrid GPU placements. The Qwen3.8-Flash-Next Q2_0 guide lists 37.6 GB of resident model weights, so this laptop would need to stream a substantial part from disk. Because the connected drive is a spinning hard drive, storage speed would matter for that mode. [Strata model guide](https://github.com/Niko1221/Strata/blob/v0.2.25/docs/MODELS.md)

## Basalt versus Strata on Blackwell

Use the same Linux Blackwell machine for both engines. For example, an RTX 5090 with 32 GB VRAM and 64 GB system RAM leaves room above Basalt's 21.1 GiB weight requirement and Strata's 32 GB RAM planning figure for the smallest Qwen3.6-35B-A3B pack. Basalt uses NVFP4 and Strata uses Unsloth's `UD-Q4_K_XL`. Report the two engine and model-pack combinations so readers can account for both differences. [Basalt model guide](https://github.com/jesdga95/basalt/blob/v0.6.2/docs/models/qwen36-35b-a3b.md) · [Strata model guide](https://github.com/Niko1221/Strata/blob/v0.2.25/docs/MODELS.md#qwen36-35b-a3b)

1. Pin both engine builds and pack revisions. Run one server at a time on loopback, with one request in flight, 4K context, drafting disabled, and reasoning disabled. Confirm actual loaded settings in the server logs.
2. Send the same three prompts to each with temperature zero and a 128-token output cap. Warm up each engine once with a separate prompt and use the same prefix-cache policy on both. Save the exact requests with the results.
3. Use one streaming client with a monotonic clock and request usage with `stream_options.include_usage`. Record time to first content, time of last content, `usage.completion_tokens`, and finish reason. Estimate streamed output speed as `(completion_tokens - 1) / (last_content_time - first_content_time)`. Report this as client-observed speed because servers may group tokens into chunks. Mark early stops and runs missing token counts or timing data, and keep those out of the fixed-length summary. [Basalt streaming response code](https://github.com/jesdga95/basalt/blob/v0.6.2/serve/api/openai.py) · [Strata benchmark protocol](https://github.com/Niko1221/Strata/blob/v0.2.25/docs/BENCHMARK_PROTOCOL.md)
4. Alternate which engine goes first across three measured rounds. Publish the median and range for each prompt, together with time to first content and hardware, cache, and offload settings. Compare the resulting numbers within this workload.

Use these prompts for the measured requests.

```text
Write a 300-word scene set in a public library just before it opens. Use concrete details about what the librarian sees and hears.
Write a Python program that counts words in a UTF-8 text file. Include input validation, error handling, and several examples. Explain the main decisions after the code.
Explain caching in about 300 words to a beginner. Use one example from a browser and one from a database, then explain why stale entries are a problem.
```
