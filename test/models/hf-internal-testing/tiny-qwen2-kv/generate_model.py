# Derives a KV-cache-only decoder from tiny-qwen35-cuda by dropping its synthetic conv/recurrent state,
# for tests of state that must be rewindable to any position (e.g. partial prefix-cache reuse).
from pathlib import Path

import onnx

here = Path(__file__).parent
model = onnx.load(here.parent / "tiny-qwen35-cuda" / "decoder.onnx")
graph = model.graph
state_tensors = {"state_increment", "state_logits.weight", "state_logits.axes"}
state_io = {
    "past_key_values.0.conv_state",
    "past_key_values.0.recurrent_state",
    "present.0.conv_state",
    "present.0.recurrent_state",
}
state_values = state_io | {"state_scalar", "state_logits_2d", "state_logits"}
nodes = [n for n in graph.node if not (set(n.input) | set(n.output)) & state_values]
for node in nodes:
    node.output[:] = ["logits" if o == "base_logits" else o for o in node.output]
del graph.node[:]
graph.node.extend(nodes)
inputs = [i for i in graph.input if i.name not in state_io]
del graph.input[:]
graph.input.extend(inputs)
outputs = [o for o in graph.output if o.name not in state_io]
del graph.output[:]
graph.output.extend(outputs)
initializers = [t for t in graph.initializer if t.name not in state_tensors]
del graph.initializer[:]
graph.initializer.extend(initializers)
onnx.checker.check_model(model)
onnx.save(model, here / "decoder.onnx")
