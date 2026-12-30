# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import torch


class Florence2Vision:
    """DaViT emission for the fixed, single-image Florence-2 encoder."""

    def vision_conv(self, name, weights, value, stride, pad, groups=1):
        return self.make_op_name(
            "Conv",
            name,
            value,
            self.weight(f"{name}/Weight", weights.weight),
            self.weight(f"{name}/Bias", weights.bias),
            strides=[stride, stride],
            pads=[pad] * 4,
            group=groups,
        )

    def vision_depthwise(self, name, weights, hidden, size, channels):
        value = self.transpose(f"{name}/ChannelsFirst", hidden, [0, 2, 1])
        value = self.reshape(f"{name}/Image", value, [1, channels, size, size])
        value = self.vision_conv(f"{name}/Conv", weights, value, 1, 1, channels)
        value = self.reshape(f"{name}/Flatten", value, [1, channels, size * size])
        value = self.transpose(f"{name}/ChannelsLast", value, [0, 2, 1])
        return self.make_op_name("Add", f"{name}/Residual", hidden, value)

    def vision_attention(self, name, weights, value, batches, length, channels, heads, spatial):
        width = channels // heads
        packed = self.linear(f"{name}/QKV", weights.qkv, value)
        packed = self.reshape(f"{name}/PackedHeads", packed, [batches, length, 3, heads, width])
        qkv = []
        for i, kind in enumerate(("Q", "K", "V")):
            part = self.make_op_name("Gather", f"{name}/{kind}", packed, self.constant(i), axis=2)
            qkv.append(self.transpose(f"{name}/{kind}Heads", part, [0, 2, 1, 3]))
        query, key, value = qkv
        scale = (width if spatial else length) ** -0.5
        query = self.make_op_name("Mul", f"{name}/Scale", query, self.constant(scale, self.io_dtype))
        if spatial:
            key = self.transpose(f"{name}/KeyTranspose", key, [0, 1, 3, 2])
        else:
            query = self.transpose(f"{name}/QueryTranspose", query, [0, 1, 3, 2])
            value = self.transpose(f"{name}/ValueTranspose", value, [0, 1, 3, 2])
        scores = self.make_op_name("MatMul", f"{name}/Scores", query, key)
        scores = self.make_op_name("Softmax", f"{name}/Softmax", scores, axis=-1)
        value = self.make_op_name("MatMul", f"{name}/Context", scores, value)
        value = self.transpose(f"{name}/MergeHeads", value, [0, 2, 1, 3] if spatial else [0, 3, 1, 2])
        value = self.reshape(f"{name}/Channels", value, [batches, length, channels])
        return self.linear(f"{name}/Out", weights.o_proj, value)

    def vision_window_attention(self, name, weights, value, size, channels, heads):
        window = self.vision.window_size
        count = size // window
        value = self.reshape(f"{name}/Partition", value, [count, window, count, window, channels])
        value = self.transpose(f"{name}/Windows", value, [0, 2, 1, 3, 4])
        value = self.reshape(f"{name}/WindowTokens", value, [count**2, window**2, channels])
        value = self.vision_attention(name, weights, value, count**2, window**2, channels, heads, spatial=True)
        value = self.reshape(f"{name}/WindowGrid", value, [count, count, window, window, channels])
        value = self.transpose(f"{name}/MergeWindows", value, [0, 2, 1, 3, 4])
        return self.reshape(f"{name}/ImageTokens", value, [1, size**2, channels])

    def vision_block(self, name, weights, hidden, size, channels, heads, spatial):
        hidden = self.vision_depthwise(f"{name}/Conv1", weights.conv1, hidden, size, channels)
        value = self.norm(f"{name}/AttentionNorm", weights.attn_norm, hidden)
        if spatial:
            value = self.vision_window_attention(f"{name}/Attention", weights.attn, value, size, channels, heads)
        else:
            value = self.vision_attention(
                f"{name}/Attention", weights.attn, value, 1, size**2, channels, heads, spatial=False
            )
        hidden = self.make_op_name("Add", f"{name}/AttentionResidual", hidden, value)
        hidden = self.vision_depthwise(f"{name}/Conv2", weights.conv2, hidden, size, channels)
        value = self.norm(f"{name}/FFNNorm", weights.mlp_norm, hidden)
        value = self.mlp(f"{name}/FFN", weights.mlp, value)
        return self.make_op_name("Add", f"{name}/FFNResidual", hidden, value)

    def encode_image(self, value, weights):
        size = self.image_size
        previous_channels = 3
        vision = self.vision
        for i, channels in enumerate(vision.dim_embed):
            name, stage = f"vision/stage_{i}", weights.stages[i]
            if i:
                if vision.patch_prenorm[i]:
                    value = self.norm(f"{name}/PatchNorm", stage.patch_norm, value)
                value = self.transpose(f"{name}/ChannelsFirst", value, [0, 2, 1])
                value = self.reshape(f"{name}/Image", value, [1, previous_channels, size, size])
            stride, pad, kernel = vision.patch_stride[i], vision.patch_padding[i], vision.patch_size[i]
            value = self.vision_conv(f"{name}/PatchConv", stage.patch_conv, value, stride, pad)
            size = (size + 2 * pad - kernel) // stride + 1
            value = self.reshape(f"{name}/Flatten", value, [1, channels, size**2])
            value = self.transpose(f"{name}/Tokens", value, [0, 2, 1])
            if not vision.patch_prenorm[i]:
                value = self.norm(f"{name}/PatchNorm", stage.patch_norm, value)
            for block, (spatial, channel) in enumerate(stage.blocks):
                block_name = f"{name}/block_{block}"
                value = self.vision_block(
                    f"{block_name}/Spatial",
                    spatial,
                    value,
                    size,
                    channels,
                    vision.num_heads[i],
                    spatial=True,
                )
                value = self.vision_block(
                    f"{block_name}/Channel",
                    channel,
                    value,
                    size,
                    channels,
                    vision.num_groups[i],
                    spatial=False,
                )
            previous_channels = channels
        return self.vision_projection(value, size, weights)

    def vision_projection(self, value, size, weights):
        column = weights.columns[:size]
        row = weights.rows[:size]
        position = torch.cat((column.unsqueeze(0).expand(size, -1, -1), row.unsqueeze(1).expand(-1, size, -1)), dim=-1)
        position = position.reshape(1, size * size, -1)
        temporal = weights.frame_positions[0]
        self.make_initializer(position, "vision/SpatialPositions", to=self.io_dtype)
        self.make_initializer(temporal, "vision/FramePosition", to=self.io_dtype)
        value = self.make_op_name("Add", "vision/SpatialEmbedding", value, "vision/SpatialPositions")
        value = self.make_op_name("Add", "vision/TemporalEmbedding", value, "vision/FramePosition")
        average = self.make_op_name("ReduceMean", "vision/SpatialAverage", value, self.constant([1]), keepdims=1)
        value = self.make_op_name("Concat", "vision/VisualFeatures", average, value, axis=1)
        value = self.make_op_name(
            "MatMul", "vision/Project", value, self.weight("vision/ProjectionWeight", weights.projection)
        )
        return self.norm("vision/ProjectionNorm", weights.projection_norm, value)
