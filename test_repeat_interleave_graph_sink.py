"""独立验证：在 Ascend 310P 上 torch.repeat_interleave 两种写法能否图下沉。

图下沉 = 用 torch.npu.NPUGraph() + torch.npu.graph(...) 把前向录制进设备图，
之后 graph.replay() 整段在设备端重放（见 vllm_ascend/compilation/acl_graph.py
里的捕获方式）。

- repeats 为 int:    输出 shape 静态已知 -> 能图下沉
- repeats 为 Tensor: 输出 shape 依赖其值 -> 触发 host sync(item) -> 破坏图捕获
                    -> 不能图下沉

关键捕获参数（缺一不可，参照仓库能跑通的 dequant 测试）：
  auto_dispatch_capture=True   # 把 aclop 自动派发到 aclnn，普通 op 才能被捕获
  capture_error_mode="thread_local"  # 延迟报错，避免部分捕获硬失败
  allow_internal_format=False  # 普通 op 用 ND 格式更易走 aclnn 路径

不依赖 pytest / vllm_ascend，直接运行:

    python test_repeat_interleave_graph_sink.py
"""

import gc

import torch
import torch_npu
torch.npu.set_compile_mode(jit_compile=False)


def fn_add(x: torch.Tensor) -> torch.Tensor:
    # 纯元素级 add，静态 shape、无 host sync，理论上一定能图下沉。
    # 仅用作环境自检：若 add 都失败，说明 NPU 图捕获配置/环境本身有问题，
    # 后续 repeat_interleave 的结论不可信。
    x = x + 1
    y = torch.add(x, x)
    x = y + 1
    return x


def fn_int_repeats(x: torch.Tensor) -> torch.Tensor:
    # repeats 是 python int，输出大小在 trace 期静态已知
    x = x + 1
    x = torch.repeat_interleave(x, 2, dim=1)  # 期望：能图下沉
    x = x + 1
    return x


def fn_tensor_repeats(x: torch.Tensor) -> torch.Tensor:
    # repeats 是设备 tensor，输出大小依赖其值（需 sum().item() 定 shape）
    x = x + 1
    x = torch.repeat_interleave(x, torch.tensor(2, device=x.device), dim=1)  # 期望：不能图下沉
    x = x + 1
    return x


def fn_tensor_repeats_output_size(x: torch.Tensor) -> torch.Tensor:
    # 镜像 sgmv_shrink/sgmv_expand：对一个 1D index 张量按 per-element repeats
    # 张量做 repeat_interleave（默认输出长度数据依赖），但传入显式 output_size
    # 绑定到一个图里已知的 shape（此处 batches*2；真实算子里是 inputs.shape[0]）。
    # 算子不再读 repeats.item() 定输出大小 -> 无 host sync -> 无数据依赖
    # (unbacked) shape -> 能图下沉。这就是 lora_ops.py 三处 sgmv_* 的修复。
    x = x + 1
    batches = x.shape[0]
    idx = torch.arange(batches, device=x.device)          # [batches]
    reps = torch.full((batches,), 2, device=x.device)     # tensor repeats
    exploded = torch.repeat_interleave(
        idx, reps, output_size=batches * 2)               # 显式 output_size
    x = x + exploded.sum()
    return x


def try_graph_sink(fn, x, name):
    """尝试把 fn 录制进 NPU 图并 replay。

    返回 (是否图下沉成功, 信息, 输出 tensor 或 None)。

    使用 auto_dispatch_capture=True 把 aclop 派发到 aclnn，capture_error_mode=
    thread_local 延迟报错。错误可能落在捕获期，也可能延后到 replay，故两阶段都接。
    """
    print(f"\n--- {name} ---")
    graph = torch.npu.NPUGraph()
    output = None

    # 阶段 1：捕获
    try:
        with torch.npu.graph(
            graph,
            capture_error_mode="thread_local",
            auto_dispatch_capture=True,
        ):
            output = fn(x)
    except RuntimeError as e:
        print(f"[捕获阶段失败] 不能图下沉")
        print(f"  RuntimeError: {e}")
        return False, f"capture failed: {e}", None
    except Exception as e:
        print(f"[捕获阶段失败] 异常类型={type(e).__name__}: {e}")
        return False, f"capture failed ({type(e).__name__}): {e}", None

    # 阶段 2：重放（thread_local 模式下，部分错误会延后到这里才抛出）
    try:
        graph.replay()
        print("[捕获 + 重放成功] 能图下沉")
        return True, "ok", output
    except RuntimeError as e:
        print(f"[重放阶段失败] 不能图下沉")
        print(f"  RuntimeError: {e}")
        return False, f"replay failed: {e}", None
    except Exception as e:
        print(f"[重放阶段失败] 异常类型={type(e).__name__}: {e}")
        return False, f"replay failed ({type(e).__name__}): {e}", None
    finally:
        # capture_error_mode="thread_local" defers errors rather than raising
        # during capture. When fn() triggers a host sync mid-capture (e.g.
        # repeat_interleave with a *tensor* repeats, which calls .item() to
        # resolve the output size), the forbidden rtMemcpy leaves the stream
        # stuck in "capturing" state. The cleanup below does its own device
        # sync (empty_cache -> npuSynchronizeDevice), which is illegal while a
        # non-RELAXED capture is active -> AclrtSynchronizeDeviceWithTimeout
        # (507001) that escapes this try/except (an exception raised in finally
        # overrides the one already handled above) and kills the whole script.
        # Guard each step so a dirty capture state is reported, not fatal.
        try:
            del graph
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass
        try:
            torch.npu.empty_cache()
        except Exception as cleanup_err:
            print(f"  [清理告警] empty_cache 失败，捕获态未干净退出、设备状态已受损，"
                  f"后续用例可能受影响: {type(cleanup_err).__name__}")


def main():
    if not torch.npu.is_available():
        print("NPU 不可用，请在 Ascend 环境（建议 310P）运行")
        return

    torch.npu.set_device(1)
    device = "npu:1"
    # 按报错提示关闭内部格式：普通 op 用 ND 格式更易走 aclnn 路径被捕获
    try:
        torch_npu.npu.config.allow_internal_format = False
    except Exception:
        pass

    try:
        print(f"device name: {torch.npu.get_device_name(0)}")
    except Exception:
        pass

    x = torch.randn(4, 8, device=device)

    # 0. 环境自检：add 一定能图下沉；若失败说明 NPU 图捕获配置/环境有问题，
    #    后续 repeat_interleave 的结论不可信，直接退出。
    ok_add, _, out_add = try_graph_sink(
        fn_add, x.clone(), "add 环境自检 (期望能图下沉)")
    if ok_add:
        expected_add = fn_add(x.clone())
        match_add = torch.allclose(out_add.cpu(), expected_add.cpu(), atol=1e-5, rtol=1e-5)
        print(f"  重放结果与 eager 一致: {match_add}")
    else:
        print("\n[环境自检失败] add 算子都无法图下沉，NPU 图捕获配置/环境异常。")
        print("可能原因（按报错排查）：")
        print("  - 缺少 auto_dispatch_capture=True：普通 op 走 aclop 路径无法被捕获")
        print("    （报错特征：'Cannot run aclop operators during NPU graph capture'）")
        print("  - allow_internal_format 需设为 False（普通 op 用 ND 格式）")
        print("  - torch_npu / CANN / HDK 版本是否支持 torch.npu.graph")
        print("  - 是否在真实的 Ascend NPU 上运行、是否有其他流占用")
        print("后续 repeat_interveal 测试结论不可信，提前退出。")
        return

    # 1. 能图下沉：int repeats
    ok_int, _, out_int = try_graph_sink(
        fn_int_repeats, x.clone(), "int repeats (期望能图下沉)")
    if ok_int:
        # 证明 op 确实被录进图（而非悄悄回退 eager）：重放结果应与 eager 一致
        expected = fn_int_repeats(x.clone())
        match = torch.allclose(out_int.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)
        print(f"  重放结果与 eager 一致: {match}")

    # 3. 能图下沉：Tensor repeats + 显式 output_size（即 sgmv_* 的修复）
    #    必须排在“Tensor repeats”之前：后者会在捕获期触发 .item() host sync，
    #    thread_local 模式下延迟报错并使设备状态受损（empty_cache 同步超时 507001），
    #    故把“期望失败”的用例放到最后，避免它的设备状态污染影响“期望成功”的用例。
    ok_out, _, out_out = try_graph_sink(
        fn_tensor_repeats_output_size, x.clone(),
        "Tensor repeats + output_size (期望能图下沉)")
    if ok_out:
        expected = fn_tensor_repeats_output_size(x.clone())
        match = torch.allclose(out_out.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)
        print(f"  重放结果与 eager 一致: {match}")

    # 2. 不能图下沉：Tensor repeats（放最后：会在捕获期触发 host sync、破坏设备状态）
    ok_tensor, _, _ = try_graph_sink(
        fn_tensor_repeats, x.clone(), "Tensor repeats (期望不能图下沉)")

    print("\n=== 结论 ===")
    print(f"add    算子   能图下沉: {ok_add}  (环境自检)")
    print(f"int    repeats 能图下沉: {ok_int}")
    print(f"Tensor repeats 能图下沉: {ok_tensor}")
    print(f"Tensor repeats + output_size 能图下沉: {ok_out}")

    if not ok_add:
        print("\n环境自检未通过，repeat_interleave 结论不可信（见上方提示）。")
    elif ok_int and not ok_tensor and ok_out:
        print("\n验证通过：int 重复能图下沉，Tensor 重复不能图下沉，")
        print("        但显式 output_size 后 Tensor 重复也能图下沉（即 sgmv 修复有效）。")
    elif not ok_int:
        print("\n注意：int repeats 也未能图下沉。可能原因：")
        print("  - repeat_interleave 在当前 torch_npu 版本没有 aclnn 实现，")
        print("    即使 auto_dispatch 也无法从 aclop 派发到 aclnn（需查 op 是否支持）。")
        print("  - 或 NPU 图捕获流/配置问题。")
    else:
        print("\n注意：Tensor repeats 也能图下沉，与预期不符。可能原因：")
        print("  - 该 op 在当前 torch_npu 版本已被特化为可在图内执行（不触发 item）")
        print("  - 原假设不再成立，请复核 repeat_interleave 的 aclnn 实现是否支持动态 shape")


if __name__ == "__main__":
    main()
