# vLLM V1 Multi-LoRA 机制要点（含 Ascend 310P 路径）

> 基于对 `vllm` 与 `vllm-ascend` 源码的追踪整理。所有结论附 file:line 依据。
> 平台默认指 Ascend 310P（`AscendDeviceType._310P`）路径。

---

## 0. 总览：两层 LRU，不是三层，不相加

vLLM V1 的 LoRA 管理是**两个嵌套的 LRU 缓存**，不是“磁盘→CPU→GPU”三层独立的池子：

| 缓存 | 变量 | 容量 | 内容 | 驱逐去向 |
|---|---|---|---|---|
| 已注册集合 | `_registered_adapters` | `max_cpu_loras` | `LoRAModel` 对象，权重在 **CPU 内存** | `pop` → 对象 GC → 回磁盘级 |
| 活跃集合（GPU 槽） | `_active_adapters` | `max_loras` | `lora_id→None` 占位（权重在 GPU stacked 张量槽） | `deactivate` → **仍留在 `_registered_adapters`**（CPU），仅清 GPU 槽 |

- `_active_adapters` ⊂ `_registered_adapters`（要进 GPU 槽必先在已注册集合）。
- **能注册的 LoRA 总数 = `max_cpu_loras`**，不是 `max_cpu_loras + max_loras`。
- GPU 满 → 降级到 CPU（仍在 registered，权重不丢，重激活不读盘）；CPU 满 → 直接丢弃（回磁盘级，重用要读盘）。

依据：`vllm/lora/model_manager.py:105-113`、`vllm/config/lora.py:118-124`。

---

## 1. 混合 batch 传给算子的权重：max_loras 整张，不是只有 active 的

场景：`max-lora=5`，batch=6，只有 2 个请求带 LoRA。

- **传给算子的是 `[max_loras, ...]` 整张 stacked 权重**（5 槽），shape 固定、只分配一次。
- 那 2 个 LoRA 占据 5 槽中的某 2 个 slot（由 LRU 分配的 index 决定）。
- 选择性发生在**每 token 的 index 层面**：有 LoRA 的 token 指向自己的槽号，无 LoRA 的 token 是 `-1`，算子内部逐行 gather / 跳过。
- 不存在“只传 2 个 LoRA 权重”的动态裁剪——那样 shape 随数据变，破坏图捕获。

依据：`vllm/lora/layers/base_linear.py:129-150`（权重张量第一维=max_loras）、`vllm/lora/model_manager.py:293-340`（slot/activate）、`vllm/lora/punica_wrapper/utils.py:54-160`（convert_mapping 构建每 token index）。

### 1.1 Ascend 310P 算子路径

`punica_npu.py:25-44`：310P（或 `max_lora_rank≥128`）走 **torch 原生** `bgmv_*` / `sgmv_*`：

- **Decode**：`bgmv_shrink/bgmv_expand`，`w_t_all` 是 `[max_loras,...]` 整张，每行 token 按自己的 index 去对应槽做 gather-GEMM，`index=-1` 的行跳过、贡献 0。
- **Prefill**：`sgmv_*`，`compute_meta`（`utils.py:15-50`）用 `torch.unique_consecutive` 把连续相同 LoRA index 的 token 聚成一个 group，只对本 batch 实际出现的 index 跑 sgmv。
- **唯一整体跳过**：`no_lora = not any(lora_id>0 ...)`（`punica_npu.py:69`），仅当整个 batch 一个 LoRA 都没有才 short-circuit。混合 batch 不跳过。

依据：`vllm_ascend/lora/punica_npu.py:25-164`、`vllm/lora/punica_wrapper/utils.py:15-50`。

---

## 2. 正在推理的 LoRA 不会被驱逐（靠 LRU touch 时机，非引用计数）

- 每个 step 推理前，`prepare_inputs` 末尾调 `set_active_loras`（`gpu_model_runner.py:2311-2318`）→ `set_active_adapters`（`lora_model_runner_mixin.py:83`）→ `_apply_adapters` 遍历 batch 里所有带 LoRA 的请求，对每个 `add_adapter` → `activate_adapter`。
- `activate_adapter`（`model_manager.py:1193-1205`）会 `touch` 把当前 LoRA 移到 LRU 最新端；`remove_oldest` 只赶另一端最旧的，**绝不赶正在被 touch 的**。
- 驱逐只发生在 slot 用满且新 LoRA 不在活跃集时；驱逐发生在推理**之前**（`prepare_inputs` 阶段），不是推理中。
- 跨 step 长生命周期的请求：只要它还在被调度，其 LoRA 每 step 被 touch，永不变成最旧；一旦不被调度（preempt/换出/完成），才可能被驱逐。

### 2.1 唯一的“硬保护”：`pin_lora`

- `pin_adapter`（`model_manager.py:1213-1232`）把 LoRA 加进 `pinned_items`，`remove_oldest` 跳过 pinned（`cache.py:179-200`）。
- **但 pin 只防 LRU 驱逐，不防显式 `remove_lora`**：`remove_lora`→`pop`→`__delitem__` 无视 pinned 直接删（`cache.py:70-78`）。

依据：`vllm/v1/worker/gpu_model_runner.py:2311-2318`、`vllm/v1/worker/lora_model_runner_mixin.py:83`、`vllm/lora/model_manager.py:1153-1232`、`vllm/utils/cache.py:70-78,179-200`。

---

## 3. 删除特定 LoRA：无引用计数，靠“用到就重载”兜底

- HTTP 层 `unload_lora_adapter`（`serving.py:221-235`）和 Engine 层 `remove_lora`（`core.py:930-931`）**都不检查是否有运行中的请求引用它**。
- `remove_adapter`（`model_manager.py:1164-1169`）：`deactivate_adapter`（摘 GPU 槽）+ 从 `_registered_adapters` pop。**不动 scheduler 里 Request 的 `lora_request` 引用**。
- **不会与 forward 并发改权重**：`remove_lora` 是 `UTILITY` 调用，在 EngineCore busy loop 的 `_process_input_queue` 同步处理（`core.py:1515-1528`），和 forward 串行（forward 期间 `future.result()` 阻塞主循环，`core.py:598`）。
- **删了又被引用怎么办**：request 的 `lora_request` 仍在 → 下一步 `set_active_loras`→`add_adapter` 发现 `#5 not in list_adapters()` → 走 `_load_adapter` **从磁盘重新加载**（`worker_manager.py:291-311`）。相当于“删了个寂寞”。
- **要真正删掉**：先 `abort` 掉所有引用它的请求（或等它们跑完），引用消失后删除才不复活。

依据：`vllm/entrypoints/openai/models/serving.py:221-280`、`vllm/v1/engine/core.py:930-931,1372-1381,1515-1528`、`vllm/lora/model_manager.py:1164-1169`、`vllm/lora/worker_manager.py:285-319`。

---

## 4. 加 LoRA 达到上限：驱逐还是失败？

V1 走 `LRUCacheWorkerLoRAManager`（`lora_model_runner_mixin.py:57`）。

### 4.1 GPU 槽满（`max_loras`）——驱逐，不失败
`activate_adapter`（`model_manager.py:1193-1205`）：`len(_active_adapters) >= lora_slots` → `remove_oldest()` 腾槽再 activate。回调 `_deactivate_adapter` 把 `lora_index_to_id[slot]=None` 清槽。

### 4.2 CPU 已注册集合满（`max_cpu_loras`）——也驱逐，不失败
`add_adapter`（`worker_manager.py:307-311`）：`len+1 > capacity` → `remove_oldest_adapter()`。
注意 V1 用 LRU 子类 `add_adapter`（`model_manager.py:1181-1191`），**不抛** “No free adapter slots”——那是基类非 LRU 版（`model_manager.py:1145-1152`）的行为，V1 不走。

### 4.3 唯一失败：单 batch 同时要用的不同 LoRA 数 > `max_loras`
`_apply_adapters`（`worker_manager.py:276-281`）`len(loras_map) > lora_slots` → `RuntimeError`。scheduler 也有断言 `len(scheduled_loras) <= max_loras`（`scheduler.py:690`），正常流程碰不到。

依据：`vllm/lora/worker_manager.py:270-319`、`vllm/lora/model_manager.py:1145-1205`、`vllm/v1/core/sched/scheduler.py:690`。

---

## 5. `max_cpu_loras` 语义与 `=0`

- 验证器强制 `max_cpu_loras >= max_loras`；`None` 时默认 `= max_loras`（`lora.py:118-124`）。
- **`=0` 非法**：当 `max_loras > 0` 时 `0 < max_loras` 抛 ValueError。

依据：`vllm/config/lora.py:44-46,116-124`。

---

## 6. `max_cpu_loras` 驱逐行为（CPU 里的 LoRA）

`max_cpu_loras=5` 满 5 个，加第 6 个：

1. **先加载**：`_load_adapter` 从磁盘读到 CPU（`device="cpu"`，`worker_manager.py:142-147`），数量**短暂超** `max_cpu_loras`（注释 `worker_manager.py:297-298`）。
2. **再判断驱逐**：`len+1 > capacity` → `remove_oldest_adapter()` 驱逐 LRU 最旧且**非 pinned** 的。
3. **再加新的** → **再 activate 进 GPU 槽**。

**关键顺序：先加载后驱逐**——确保新 LoRA 校验通过才赶旧的，加载失败不误伤旧的（两头空风险）。

依据：`vllm/lora/worker_manager.py:285-319`、`vllm/lora/model_manager.py:1207-1211`、`vllm/utils/cache.py:185-200`。

---

## 7. 边缘场景：req 用 lora1 还在调度，但 add_lora 把 lora1 从 CPU 驱逐了

### 7.1 能发生吗？——可能，但概率被 touch 压低
- 外部 `add_lora` 走 UTILITY，在 step 之间同步执行，和 forward 串行。
- lora1 若上个 step 被 `activate_adapter` → `self._registered_adapters[lora_id]`（`__getitem__`，默认 `update_info=True`）会 touch（move_to_end）到最新端，正常不会被选为最旧。
- 但若 lora1 **本 step 没被调度**（preempt/未选中），未被 touch，随时间老化，外部 `add_lora` 恰好撑满 CPU 时，lora1 可能成最旧被驱逐。

### 7.2 发生时会出错吗？——不会，回调保证状态自洽
`_registered_adapters` 的 `deactivate_fn` 是 `deactivate_adapter`（非下划线版，`model_manager.py:107`），驱逐时 `_on_remove` → `deactivate_adapter`（`model_manager.py:1138-1143`）：

```python
def deactivate_adapter(self, adapter_id):
    if adapter_id not in self._active_adapters:
        return False                  # 不在GPU槽:仅删CPU注册,无副作用
    self._deactivate_adapter(adapter_id)   # 在GPU槽:清 lora_index_to_id[slot]=None + reset权重
    self._active_adapters.pop(adapter_id)  # 从活跃集合移除
    return True
```

**驱逐活跃 LoRA 会连带清 GPU 槽**，无“CPU 删了但 GPU 槽还指向它”的悬挂指针。

### 7.3 还在调度的请求怎么办？——下一步重新加载
- request 的 `lora_request` 仍指向 lora1（`LoraState.lora_requests[req_id]` 还在，`lora_utils.py:81-88`）。
- 下一步 A 被调度 → `add_adapter(lora1)` 发现不在 `list_adapters()` → `_load_adapter` 从磁盘重新加载回 CPU → 再激活进 GPU。
- 表现：功能正确，代价是磁盘 IO 抖动（被驱逐的活跃 LoRA 下一步重载）。
- vLLM 自己承认此场景：`set_adapter_mapping` 注释（`model_manager.py:1154-1162`）“an out-of-band add_lora() can LRU-evict and reassign slots while the running batch ... is unchanged”。

### 7.4 避免抖动
- `pin_lora(lora1)`：CPU 驱逐跳过它（注意不防显式 `remove_lora`）。
- 调大 `max_cpu_loras`。

依据：`vllm/lora/model_manager.py:65-68,107,1138-1162`、`vllm/lora/worker_manager.py:285-319`、`vllm/v1/worker/gpu/lora_utils.py:76-113`、`vllm/utils/cache.py:61-68,120-122`。

---

## 8. 核心安全模型总结

vLLM V1 **没有**“请求在跑就给 LoRA 加引用计数/加锁”的机制。正确性靠两件事兜底：

1. **串行化**：所有 LoRA 增删（`add_lora`/`remove_lora`，UTILITY 调用）与 forward 在 EngineCore busy loop 里串行，不会并发改权重（`core.py:1372-1381`）。
2. **用到就重载**：被驱逐/删除的 LoRA，只要还有请求引用，下一步 `add_adapter` 自动从磁盘重新加载（`worker_manager.py:291-311`）；驱逐回调保证 GPU 槽状态自洽（`model_manager.py:1138-1143`）。

最坏情况是**性能抖动**（活跃 LoRA 被驱逐后下一步重载），不是正确性错误。要彻底删除一个正在被使用的 LoRA，需上层自行先 abort 引用它的请求。
