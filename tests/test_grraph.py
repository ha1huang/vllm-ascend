import torch
import torch_npu
torch.npu.set_compile_mode(jit_compile=False)

graph1 = torch.npu.NPUGraph()
x = torch.randn([10, 10]).npu()
with torch.npu.graph(graph1):
    x = torch.add(x, 1)

graph1.replay()

print(x)