// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
#pragma once
#include "filesystem.h"
#include "provider_options.h"

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>

namespace Generators {

struct RuntimeSettings;

struct TokenizerMemoryData {
  std::string config_json;
  std::string tokenizer_json;
};

struct Config {
  Config() = default;
  Config(const fs::path& path, std::string_view json_overlay,
         std::optional<std::string_view> memory_json = std::nullopt);

  struct Defaults {
    // Decoder names
    static constexpr std::string_view InputIdsName = "input_ids";
    static constexpr std::string_view AttentionMaskName = "attention_mask";
    static constexpr std::string_view PositionIdsName = "position_ids";
    static constexpr std::string_view PastKeyName = "past_key_values.%d.key";
    static constexpr std::string_view PastValueName = "past_key_values.%d.value";
    static constexpr std::string_view PastConvName = "past_key_values.%d.conv_state";
    static constexpr std::string_view PastRecurrentName = "past_key_values.%d.recurrent_state";
    static constexpr std::string_view LogitsName = "logits";
    static constexpr std::string_view PresentKeyName = "present.%d.key";
    static constexpr std::string_view PresentValueName = "present.%d.value";
    static constexpr std::string_view PresentConvName = "present.%d.conv_state";
    static constexpr std::string_view PresentRecurrentName = "present.%d.recurrent_state";
    static constexpr std::string_view StateUpdateCaptureCountName = "state_update_capture_count";
    static constexpr std::string_view StateUpdateActiveName = "state_update_active";
    static constexpr std::string_view StateUpdateConvValueName = "state_update.%d.conv_value";
    static constexpr std::string_view StateUpdateRecurrentCapsuleName = "state_update.%d.recurrent_capsule";
    static constexpr std::string_view HiddenStatesName = "hidden_states";
    static constexpr std::string_view RnnStatesName = "rnn_states";
    static constexpr std::string_view RnnStatesPrevName = "rnn_states_prev";
    static constexpr std::string_view CumulativeSequenceLengthsName = "cumulative_sequence_lengths";
    static constexpr std::string_view SequenceLengthsName = "sequence_lengths";
    static constexpr std::string_view PastSequenceLengthsName = "past_sequence_lengths";
    static constexpr std::string_view BlockTableName = "block_table";
    static constexpr std::string_view BlockTableWindowedName = "block_table_windowed";
    static constexpr std::string_view AttentionMetadataName = "attention_metadata";

    // Speech encoder names
    static constexpr std::string_view AudioAttentionMaskName = "audio_attention_mask";
    static constexpr std::string_view AudioSizesName = "audio_sizes";
    static constexpr std::string_view AudioLengthsName = "audio_lengths";
    static constexpr std::string_view AudioProjectionModeName = "audio_projection_mode";
    static constexpr std::string_view AudioFeaturesName = "audio_features";
    static constexpr std::string_view NumAudioTokens = "num_audio_tokens";
    static constexpr std::string_view OutputCrossQKName = "output_cross_qk_%d";

    // Vision encoder names
    static constexpr std::string_view PixelValuesName = "pixel_values";
    static constexpr std::string_view ImageSizesName = "image_sizes";
    static constexpr std::string_view ImageGridThwName = "image_grid_thw";
    static constexpr std::string_view ImageAttentionMaskName = "image_attention_mask";
    static constexpr std::string_view PixelPositionIdsName = "pixel_position_ids";
    static constexpr std::string_view ImageFeaturesName = "image_features";
    static constexpr std::string_view NumImageTokens = "num_image_tokens";

    // Embedding names
    static constexpr std::string_view AudioEmbedsName = "audio_embeds";
    static constexpr std::string_view InputsEmbedsName = "inputs_embeds";

    // Generation names
    static constexpr std::string_view PastKeyValuesLengthName = "past_key_values_length";
    static constexpr std::string_view PastSequenceLengthName = "past_sequence_length";
    static constexpr std::string_view CurrentSequenceLengthName = "current_sequence_length";
    static constexpr std::string_view TotalSequenceLengthName = "total_sequence_length";
    static constexpr std::string_view CacheIndirectionName = "cache_indirection";
    static constexpr std::string_view CacheWriteIndicesName = "cache_write_indices";
    static constexpr std::string_view AlignmentHeadsName = "alignment_heads";
    static constexpr std::string_view TokenTypeIdsName = "token_type_ids";

    // Encoder names
    static constexpr std::string_view EncoderHiddenStatesName = "encoder_hidden_states";
    static constexpr std::string_view EncoderOutputsName = "encoder_outputs";
    static constexpr std::string_view EncoderAttentionMaskName = "encoder_attention_mask";

    // Cache-aware streaming encoder names
    static constexpr std::string_view EncoderInputLengthsName = "length";
    static constexpr std::string_view CacheLastChannelName = "cache_last_channel";
    static constexpr std::string_view CacheLastTimeName = "cache_last_time";
    static constexpr std::string_view CacheLastChannelLenName = "cache_last_channel_len";
    static constexpr std::string_view LangIdName = "lang_id";
    static constexpr std::string_view EncoderOutputLengthsName = "encoded_lengths";
    static constexpr std::string_view CacheLastChannelNextName = "cache_last_channel_next";
    static constexpr std::string_view CacheLastTimeNextName = "cache_last_time_next";
    static constexpr std::string_view CacheLastChannelLenNextName = "cache_last_channel_len_next";

    // Cross present key/value names
    static constexpr std::string_view CrossPresentKeyName = "present_key_cross_%d";
    static constexpr std::string_view CrossPresentValueName = "present_value_cross_%d";

    // Joiner names
    static constexpr std::string_view JoinerEncoderOutputsName = "encoder_outputs";
    static constexpr std::string_view JoinerDecoderOutputsName = "decoder_outputs";
    static constexpr std::string_view JoinerLogitsName = "outputs";

    // Tool-calling and reasoning token ID config field names.
    //   bot = beginning of tool (call), eot = end of tool (call)
    //   bor = beginning of reasoning,   eor = end of reasoning
    static constexpr std::string_view BotTokenIdName = "bot_token_id";
    static constexpr std::string_view EotTokenIdName = "eot_token_id";
    static constexpr std::string_view BorTokenIdName = "bor_token_id";
    static constexpr std::string_view EorTokenIdName = "eor_token_id";
  };

  fs::path config_path;   // Path of the config directory
  fs::path package_root;  // Package root if loaded from a model package, otherwise empty.

  // When loaded from a model package, resolves path-shaped genai_config.json values through
  // ORT's package resolver: a "sha256:<hex>[/tail]" content-addressed shared-asset reference
  // (honoring manifest overrides) or a plain relative path against base_dir. Empty for flat
  // model directories. Captures the OrtModelPackageContext to keep it alive for resolution.
  std::function<fs::path(const fs::path& base_dir, std::string_view value)> package_resolver;

  // Resolves a path-like string from genai_config.json. Empty -> config_path. When loaded
  // from a package, delegates to package_resolver (sha256: shared assets, relative paths);
  // otherwise the value is joined with config_path.
  fs::path ResolvePath(std::string_view value) const;

  using NamedString = Generators::NamedString;
  using DeviceFilteringOptions = Generators::DeviceFilteringOptions;
  using ProviderOptions = Generators::ProviderOptions;

  struct SessionOptions {
    std::optional<int> intra_op_num_threads;
    std::optional<int> inter_op_num_threads;
    std::optional<bool> enable_cpu_mem_arena;
    std::optional<bool> enable_mem_pattern;
    std::optional<bool> use_deterministic_compute;
    std::optional<std::string> log_id;
    std::optional<int> log_severity_level;
    std::optional<int> log_verbosity_level;
    std::optional<std::string> enable_profiling;
    // Custom-op library or libraries registered on the session options: custom_ops_library is registered first,
    // followed by custom_ops_libraries in order, with duplicate resolved paths registered once. Every entry must
    // resolve to an existing file in the model folder, a registered EP library directory, or the current working
    // directory (entries are not searched via LD_LIBRARY_PATH / PATH). OverlayConfig appends to custom_ops_libraries
    // (an empty [] overlay leaves existing entries unchanged).
    std::optional<std::string> custom_ops_library;
    std::vector<std::string> custom_ops_libraries;
    std::optional<GraphOptimizationLevel> graph_optimization_level;

    // TODO(baijumeswani): Sharing env allocators across sessions leads to crashes on windows and iOS.
    //                     Identify the reason for the crash to enable allocator sharing by default.

    std::vector<NamedString> config_entries;  // Entries go into OrtSessionOptions::AddConfigEntry
    std::vector<ProviderOptions> provider_options;
    std::vector<std::string> providers;  // List of providers to use at runtime, not persisted in the json currently
  };

  using RunOptions = std::vector<NamedString>;  // Entries go into OrtRunOptions::AddConfigEntry

  enum class TimestampLevel {
    Off,      // Do not collect or return timestamp metadata.
    Word,     // Return completed word records.
    Segment,  // Return completed segment records while constructing words internally.
    All,      // Return completed word and segment records; character records are out of scope.
  };

  struct Model {
    std::string type;

    std::string tokenizer_dir;  // Directory containing tokenizer files. Empty means alongside genai_config.json. Resolved via Config::ResolvePath.

    int pad_token_id{};             // The id of the padding token.
    std::vector<int> eos_token_id;  // The end-of-stream tokens (when set as a single value it is converted to a vector with one value).
    int bos_token_id{};             // The id of the beginning-of-stream token.
    int sep_token_id{};             // The id of the separation token.
    int decoder_start_token_id{};   // If an encoder-decoder model starts decoding with a different token than bos, the id of that token.

    // Multimodal token IDs (used by Qwen-VL, Gemma4, and other VLM/MMM models)
    int image_token_id{};
    int audio_token_id{};
    int boa_token_id{};  // Beginning-of-audio token ID
    int video_token_id{};
    int vision_start_token_id{};

    // Tool-calling and reasoning token IDs.
    // Follows the bos/eos/pad naming convention:
    //   bot = beginning of tool (call), eot = end of tool (call)
    //   bor = beginning of reasoning,   eor = end of reasoning
    std::optional<int> bot_token_id;
    std::optional<int> eot_token_id;
    std::optional<int> bor_token_id;
    std::optional<int> eor_token_id;

    int vocab_size{};
    int context_length{};

    // Streaming ASR / RNNT model parameters
    int num_mels{};
    int fft_size{};
    int hop_length{};
    int win_length{};
    float preemph{};
    float log_eps{};
    float norm_eps{};
    int subsampling_factor{};
    int left_context{};
    int conv_context{};
    int pre_encode_cache_size{};
    int sample_rate{};
    int chunk_samples{};
    int blank_id{};
    int max_symbols_per_step{};

    // Controls timestamp output: off, completed words, completed segments, or words and segments.
    TimestampLevel timestamp_level{TimestampLevel::Off};
    // Punctuation strings that complete a segment. An empty list disables punctuation segmentation.
    std::vector<std::string> segment_separators{".", "?", "!"};
    // Optional minimum inter-word gap in seconds that starts a new segment.
    std::optional<double> segment_gap_threshold_seconds;

    // Parakeet TDT (Token-and-Duration Transducer) parameters
    int left_context_samples{};
    int right_context_samples{};
    std::vector<int> tdt_durations;  // e.g., {0, 1, 2, 3, 4}

    struct Encoder {
      std::string filename;
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;

      int hidden_size{};
      int num_attention_heads{};
      int num_hidden_layers{};
      int num_key_value_heads{};
      int head_size{};

      struct Inputs {
        std::string input_ids{Defaults::InputIdsName};
        std::string embeddings{Defaults::InputsEmbedsName};
        std::string attention_mask{Defaults::AttentionMaskName};
        std::string position_ids{Defaults::PositionIdsName};
        std::string audio_features{Defaults::AudioFeaturesName};
        // Cache-aware streaming encoder I/O names
        std::string input_lengths{Defaults::EncoderInputLengthsName};
        std::string cache_last_channel{Defaults::CacheLastChannelName};
        std::string cache_last_time{Defaults::CacheLastTimeName};
        std::string cache_last_channel_len{Defaults::CacheLastChannelLenName};
        std::string lang_id{Defaults::LangIdName};
      } inputs;

      struct Outputs {
        std::string encoder_outputs{Defaults::EncoderOutputsName};
        std::string hidden_states{Defaults::EncoderHiddenStatesName};
        std::string cross_present_key_names{Defaults::CrossPresentKeyName}, cross_present_value_names{Defaults::CrossPresentValueName};
        // Cache-aware streaming encoder output names
        std::string output_lengths{Defaults::EncoderOutputLengthsName};
        std::string cache_last_channel_next{Defaults::CacheLastChannelNextName};
        std::string cache_last_time_next{Defaults::CacheLastTimeNextName};
        std::string cache_last_channel_len_next{Defaults::CacheLastChannelLenNextName};
      } outputs;
    } encoder;

    // An initializer whose bytes the sessions take from one device buffer (OrtApi::AddInitializer) instead of
    // each loading its own copy. Entries naming the same file range and data type share that buffer even when
    // their shapes differ, so a graph can view the bytes with the shape it declares.
    struct SharedInitializer {
      std::string name;
      std::string data_file;
      std::string offset;
      std::string length;
      int data_type{};
      std::vector<int64_t> shape;
    };

    struct Embedding {
      std::string filename;
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;
      bool prefault{true};
      std::vector<SharedInitializer> shared_initializers;  // Read by the multimodal pipeline, e.g. a table tied to the LM head

      struct Inputs {
        std::string input_ids{Defaults::InputIdsName};
        std::string image_features{Defaults::ImageFeaturesName};
        std::string audio_features{Defaults::AudioFeaturesName};
      } inputs;

      struct Outputs {
        std::string embeddings{Defaults::InputsEmbedsName};
        std::string per_layer_inputs;  // Gemma4: per-layer conditioning from embedding to decoder
      } outputs;
    } embedding;

    struct Engram {
      std::string filename;
      size_t cache_capacity{4096};
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;

      struct Inputs {
        std::string input_ids{Defaults::InputIdsName};
        std::string past_tokens{"past_ple_tokens"};
      } inputs;

      struct Outputs {
        std::string embeddings{"engram_embeddings"};
        std::string present_tokens{"present_ple_tokens"};
      } outputs;
    } engram;

    struct Vision {
      std::string filename;
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;

      // Qwen VL specific vision config values.
      // These are only needed for the QNN 3-stage pipeline (patch_embed → vision_attn → patch_merger),
      // where the C++ runtime computes window attention indices between stages.
      // For standard single-ONNX CUDA/CPU models, windowing is baked into the ONNX graph
      // and these values are unused.
      int spatial_merge_size{2};
      float tokens_per_second{2.0f};
      int num_visual_tokens{0};  // Fixed visual tokens per image; must be > 0 for videochat_flash_qwen
      int patch_size{14};        // Qwen2.5-VL uses 14, Qwen3-VL uses 16
      int window_size{0};        // Used by CalculateWindowIndex() in QNN pipeline only.
                                 // 0 = auto-compute as patch_size * spatial_merge_size * 2
                                 // Qwen2.5-VL default: 56 (14*4), Qwen3-VL default: 64 (16*4)

      // LFM2-VL: patch-sequence length every image is padded to so one batch shares a vision run.
      // 0 = pad to the longest image in the batch. Shipped models: max_image_tokens * downsample_factor^2 = 1024.
      int max_num_patches{0};

      std::string config_filename{"processor_config.json"};
      std::optional<std::string> adapter_filename{};

      // Vision pipeline support (patch embed -> vision attn -> patch merger)
      struct PipelineModel {
        std::string filename;
        std::optional<SessionOptions> session_options;
        std::optional<RunOptions> run_options;
        std::string model_id;              // Identifier used to link outputs to subsequent stages
        std::vector<std::string> inputs;   // Graph input names
        std::vector<std::string> outputs;  // Graph output names
        bool run_on_cpu{false};            // If true force CPU EP when multiple EPs are configured
      };
      std::vector<PipelineModel> pipeline;  // Ordered pipeline models

      struct Inputs {
        std::string pixel_values{Defaults::PixelValuesName};
        std::string pixel_position_ids{Defaults::PixelPositionIdsName};
        std::string image_sizes{Defaults::ImageSizesName};
        std::string image_grid_thw{Defaults::ImageSizesName};          // Qwen2.5-VL uses image_grid_thw, defaults to image_sizes
        std::string attention_mask{Defaults::ImageAttentionMaskName};  // image attention mask
      } inputs;

      struct Outputs {
        std::string image_features{Defaults::ImageFeaturesName};
      } outputs;
    } vision;

    struct Speech {
      std::string filename;
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;

      std::string config_filename{"audio_processor_config.json"};
      std::optional<std::string> adapter_filename{};

      struct Inputs {
        std::string audio_embeds{Defaults::AudioEmbedsName};
        std::string attention_mask{Defaults::AudioAttentionMaskName};
        std::string audio_sizes{Defaults::AudioSizesName};
        std::string audio_lengths{Defaults::AudioLengthsName};  // per-clip valid frame count of audio_embeds (LFM2-Audio)
        std::string audio_projection_mode{Defaults::AudioProjectionModeName};
      } inputs;

      struct Outputs {
        std::string audio_features{Defaults::AudioFeaturesName};
      } outputs;
    } speech;

    // Speech output of LFM2-Audio: the depthformer turns one decoder hidden state into a frame of
    // audio codes, one per codebook, and the audio embedding turns that frame back into the decoder's
    // next input. Empty filenames leave the model answering in text only.
    struct AudioOutput {
      struct Graph {
        std::string filename;
        std::optional<SessionOptions> session_options;
      };
      Graph depthformer;
      Graph embedding;
      int num_codebooks{8};
      int codebook_size{2049};        // entries per codebook; the last one is the end-of-audio code
      int audio_start_token_id{128};  // <|audio_start|>: the rest of a sequential answer is speech
      int text_end_token_id{130};     // <|text_end|>: the text of an interleaved answer is over
      int interleaved_n_text{6};      // text tokens per turn of an interleaved answer
      int interleaved_n_audio{12};    // audio frames per turn of an interleaved answer
    } audio_output;

    struct Joiner {
      std::string filename;
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;

      struct Inputs {
        std::string encoder_outputs{Defaults::JoinerEncoderOutputsName};
        std::string decoder_outputs{Defaults::JoinerDecoderOutputsName};
      } inputs;

      struct Outputs {
        std::string logits{Defaults::JoinerLogitsName};
      } outputs;
    } joiner;

    struct VAD {
      std::string filename;
      float threshold{0.5f};
      int silence_duration_ms{500};
      int prefix_padding_ms{300};
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;
    } vad;

    struct Moonshine {
      std::string frontend_filename;
      std::string encoder_filename;
      std::string adapter_filename;
      std::string cross_kv_filename;
      std::string decoder_kv_filename;

      int sample_buffer_size{};
      int conv1_buffer_size{};
      int conv2_buffer_size{};

      // Encoder sliding-window geometry.
      int total_lookahead{};
      int left_context_frames{};

      // Decoder token-emission cap & frame rate.
      int max_seq_len{};
      float tokens_per_second{};
      float seconds_per_memory_frame{};

      // Segmentation limits (hard cap + VAD-silence min duration), in memory frames.
      int max_segment_memory_frames{};
      int min_segment_memory_frames{};

      // Optional per-submodel ORT graph I/O name overrides. If a field is left
      // empty in genai_config.json, the runtime falls back to the built-in
      // Moonshine default (see MoonshineConfig::PopulateFromConfig). This
      // lets a future model rename an input/output without a rebuild.
      struct Frontend {
        struct Inputs {
          std::string audio_chunk;
          std::string sample_buffer;
          std::string sample_len;
          std::string conv1_buffer;
          std::string conv2_buffer;
          std::string frame_count;
        } inputs;
        struct Outputs {
          std::string features;
          std::string sample_buffer;
          std::string sample_len;
          std::string conv1_buffer;
          std::string conv2_buffer;
          std::string frame_count;
        } outputs;
      } frontend;

      struct Encoder {
        struct Inputs {
          std::string features;
        } inputs;
        struct Outputs {
          std::string encoded;
        } outputs;
      } encoder;

      struct Adapter {
        struct Inputs {
          std::string encoded;
          std::string pos_offset;
        } inputs;
        struct Outputs {
          std::string memory;
        } outputs;
      } adapter;

      struct CrossKv {
        struct Inputs {
          std::string memory;
        } inputs;
        struct Outputs {
          std::string k_cross;
          std::string v_cross;
        } outputs;
      } cross_kv;

      struct DecoderKv {
        struct Inputs {
          std::string token;
          std::string k_self;
          std::string v_self;
          std::string k_cross;
          std::string v_cross;
        } inputs;
        struct Outputs {
          std::string logits;
          std::string k_self;
          std::string v_self;
          std::string k_cross;
          std::string v_cross;
        } outputs;
      } decoder_kv;
    } moonshine;

    struct GgufTensorMapping {
      std::string onnx_name;
      std::string gguf_name;
      std::string file;
      int data_type{};
      std::vector<int64_t> shape;
      bool has_shape{};
      bool share{};
      bool has_share{};
    };

    struct GgufInitializers {
      std::string config_file;
      std::vector<std::string> files;
      std::vector<GgufTensorMapping> tensors;
      bool share{};
      bool has_share{};
    };

    struct Decoder {
      std::string filename;
      SessionOptions session_options;
      std::optional<RunOptions> run_options;
      std::vector<SharedInitializer> shared_initializers;
      GgufInitializers gguf_initializers;

      int prefill_sequence_length{};

      int hidden_size{};          // Not currently used, potentially useful for embeddings in the future
      int num_attention_heads{};  // Not currently used, potentially useful if num_key_value_heads isn't set
      int num_key_value_heads{};
      int num_hidden_layers{};
      int head_size{};
      // Compact per-token state transitions a forward captures so a partial accept can be replayed
      // without rerunning the model. 0 means the model does not export the state-update bindings.
      int state_update_capacity{};
      // True only when the exported selected-logits decoder graph is verified to accept zero rows
      // on `logits_indices` without altering state/KV updates or failing shape checks.
      bool allow_zero_selected_logits{false};

      // Hybrid SSM+Attention (LFM2) parameters
      std::vector<std::string> layer_types;  // Per-layer type: "conv", "full_attention" or "sliding_attention"
      int conv_cache_size{};                 // Convolution cache width (conv_L_cache from HF config)
      int64_t ple_token_pad_id{-1};
      int indexer_compress_ratio{};  // Zero means unspecified by an older export.

      struct SlidingWindow {               // Sliding window parameters for models that process input prompt in chunks
        int window_size{};                 // The size of the window to slide over the input prompt
        int pad_value{};                   // The key-value cache padding value to use for the sliding window for inactive tokens
        std::string alignment{"right"};    // The alignment of the window, either "left" or "right"
        bool slide_key_value_cache{true};  // Whether to slide the key-value cache along with the input prompt
        bool slide_inputs{true};           // Whether to slide the input prompt along with the key-value cache
        std::vector<int> layers;           // Layer indices that use sliding window attention (for models with alternating patterns)
        // Extra key-value cache positions allocated beyond window_size on execution providers that
        // own eviction themselves (CUDA and CPU GroupQueryAttention with sliding_window_cache=1).
        // 0 means "use the EP default": 0 for CUDA (optimal — launch overhead dominates, attention
        // is O(W) regardless of C), 16 for CPU (optimal — amortises O(C) shift traffic at W+16).
        // Set explicitly to cover a whole prefill chunk or to tune the amortisation tradeoff.
        int cache_slack{0};
      };
      std::optional<SlidingWindow> sliding_window;

      struct KvCache {
        struct SideFormat {
          std::string dtype;        // auto|fp16|bf16|fp8_e4m3|int8|int4|nvfp4
          std::string granularity;  // auto|none|per_tensor|per_channel|per_token_head|per_group:<N>
          std::string spec;         // optional full canonical KvFormat spec string
        };
        struct FormatOverride {
          std::vector<int> layers;
          std::string kind;  // "full" | "sliding"
          std::string preset;
          SideFormat k;
          SideFormat v;
        };
        struct Format {
          // preset (int8_g64|fp8_token_head|nvfp4_g16|k8v4|k4v4_cptc|k4v2_cptc|k2v2_cptc|fp8_tensor), shorthand
          // (int8|fp8|bf16|...), or a pair spec "k=<spec>|v=<spec>"
          std::string preset;
          SideFormat k;
          SideFormat v;
          bool strict{true};
          std::vector<FormatOverride> overrides;
        };
        Format format;
      };
      std::optional<KvCache> kv_cache;

      enum class StateGroupKind {
        Invalid,
        PagedKeyValue,
        FixedConv,
        FixedRecurrent,
        FixedPle,
        FixedIndexer,
      };

      enum class StateUpdateKind {
        Invalid,
        CausalConv,
        GatedDeltaNet,
        Ple,
        Indexer,
      };

      static constexpr int MaxStateUpdateCapacity = 32;

      struct StateUpdate {
        int capacity{};
        bool enabled{true};
        int key_head_count{};
        int compress_ratio{};
        // Recurrence transitions per token in a fixed_recurrent capsule. A model that runs several delta steps per
        // token (gated DeltaProduct expanded into consecutive GatedDeltaNet rows) captures capacity * this many
        // transitions, and a kept prefix of n tokens replays n * this many of them.
        int transitions_per_token{1};
      };

      struct StateGroup {
        StateGroupKind kind{StateGroupKind::Invalid};
        std::vector<int> layer_ids;
        std::optional<StateUpdate> state_update;
      };

      // Absence preserves the legacy dense, sequential paged-KV contract.
      std::optional<std::vector<StateGroup>> state_groups;

      struct Inputs {
        std::string input_ids{Defaults::InputIdsName};
        std::string embeddings{Defaults::InputsEmbedsName};
        std::string engram_embeddings;
        std::string attention_mask{Defaults::AttentionMaskName};
        std::string position_ids{Defaults::PositionIdsName};
        std::string rotary_position_ids;
        std::string past_key_names{Defaults::PastKeyName};
        std::string past_value_names{Defaults::PastValueName};
        std::string past_key_scale_names;
        std::string past_value_scale_names;
        std::string past_names;  // When key/value pairs are combined
        std::string cross_past_key_names, cross_past_value_names;
        std::string past_key_values_length{Defaults::PastKeyValuesLengthName};
        std::string past_sequence_length{Defaults::PastSequenceLengthName};
        std::string current_sequence_length{Defaults::CurrentSequenceLengthName};
        std::string total_sequence_length{Defaults::TotalSequenceLengthName};
        std::string cache_indirection{Defaults::CacheIndirectionName};
        std::string cache_write_indices{Defaults::CacheWriteIndicesName};
        std::string encoder_hidden_states{Defaults::EncoderHiddenStatesName};
        std::string rnn_prev_states{Defaults::RnnStatesPrevName};
        std::string encoder_attention_mask{Defaults::EncoderAttentionMaskName};
        std::string cumulative_sequence_lengths{Defaults::CumulativeSequenceLengthsName};
        std::string past_sequence_lengths{Defaults::PastSequenceLengthsName};
        std::string block_table{Defaults::BlockTableName};
        // Second block table read by the sliding-window layers. Their cache is a ring of blocks, so
        // this table repeats a request's few blocks across the columns instead of listing distinct
        // ones. Empty when the model has no windowed paged layers.
        std::string block_table_windowed{Defaults::BlockTableWindowedName};
        std::string attention_metadata{Defaults::AttentionMetadataName};
        // Packed token rows to project through the LM head. Empty for legacy full-logits models.
        std::string logits_indices;
        std::string past_conv_names{Defaults::PastConvName};  // Conv cache input name template (LFM2)
        std::string past_recurrent_names{Defaults::PastRecurrentName};
        std::string past_ple_token_names;
        std::string past_ple_conv_names;
        std::string past_indexer_names;
        std::string past_indexer_kv_buffer_names;
        std::string past_indexer_state_lengths_names;
        std::string state_update_capture_count{Defaults::StateUpdateCaptureCountName};  // Per-sequence capture count
        std::string state_update_active{Defaults::StateUpdateActiveName};               // Capture enable flag
        // Deferred state updates (optional): per-sequence pending transition count, plus per-layer
        // inputs that feed back the previous step's captured conv values / recurrent capsules.
        std::string state_update_pending_count;
        std::string past_state_update_conv_value_names;
        std::string past_state_update_recurrent_capsule_names;

        // Last hidden-state input (e.g. the MTP head consumes the main model's hidden state).
        // Empty unless the model graph takes a hidden_states input.
        std::string hidden_states;

        // RNNT decoder inputs
        std::string targets;
        std::string lstm_hidden_state;
        std::string lstm_cell_state;

        // Gemma4 per-layer inputs (e.g. per-layer embeddings from embedding model)
        std::string per_layer_inputs;

        // Parakeet TDT decoder (prediction network) extra inputs
        std::string targets_length;
        std::string tree_parent_ids;
      } inputs;

      struct Outputs {
        std::string logits{Defaults::LogitsName};
        std::string present_key_names{Defaults::PresentKeyName};
        std::string present_value_names{Defaults::PresentValueName};
        std::string present_key_scale_names;
        std::string present_value_scale_names;
        std::string present_names;  // When key/value pairs are combined
        std::string output_cross_qk_names{Defaults::OutputCrossQKName};
        std::string rnn_states{Defaults::RnnStatesName};
        std::string present_conv_names{Defaults::PresentConvName};  // Conv cache output name template (LFM2)
        std::string present_recurrent_names{Defaults::PresentRecurrentName};
        std::string present_ple_token_names;
        std::string present_ple_conv_names;
        std::string present_indexer_names;
        std::string present_indexer_kv_buffer_names;
        std::string present_indexer_state_lengths_names;
        std::string state_update_indexer_value_names;
        std::string state_update_indexer_row_names;
        std::string state_update_conv_value_names{Defaults::StateUpdateConvValueName};
        std::string state_update_recurrent_capsule_names{Defaults::StateUpdateRecurrentCapsuleName};
        std::string state_update_ple_token_names;
        std::string state_update_ple_conv_value_names;
        std::string state_update_indexer_names;
        std::string hidden_states;  // Last hidden state output (when exported with include_hidden_states; e.g. fed to the MTP head)
        // Residual streams tapped at model.dflash2.aux_hidden_state_layers, concatenated on the
        // last axis. Empty unless the model was exported with aux_hidden_state_layers.
        std::string aux_hidden_states;

        // RNNT decoder outputs
        std::string outputs;
        std::string lstm_hidden_state;
        std::string lstm_cell_state;

        // Parakeet TDT decoder (prediction network) extra outputs
        std::string outputs_length;
      } outputs;

      struct PipelineModel {
        std::string filename;
        std::optional<SessionOptions> session_options;
        std::optional<RunOptions> run_options;

        std::string model_id;
        std::vector<std::string> inputs;
        std::vector<std::string> outputs;
        std::unordered_map<std::string, std::string> output_names_forwarder;
        bool run_on_prompt{true};
        bool run_on_token_gen{true};
        bool is_lm_head{false};
        bool inherit_session_options{false};  // If true, the top level (decoder) session options are used as the
                                              // base for this component's session options, which are then overlaid
                                              // on top of them.
        int reset_session_idx{-1};            // Some models cannot keep all the ort sessions in memory at once due to memory constraints.
                                              // This is the index of the session that needs to be reset during the execution of the current session.
                                              // This is a temporary solution until the QNN driver updates are available.
                                              // Once the driver updates are available, this option will be deprecated.
      };

      std::vector<PipelineModel> pipeline;

    } decoder;

    // Multi-token-prediction (MTP) self-speculative head metadata (e.g. Qwen3.6). The caller
    // loads the head as a separate Model; MtpGenerator uses this block to map the main model's
    // hidden-state output and the head's feedback output.
    struct Mtp {
      bool enabled{true};
      struct IndexShare {
        bool enabled{false};
        int base_capacity{};
        int max_draft_tokens{};
        std::string indices_input{"past_indices"};
        std::string counts_input{"past_counts"};
        std::string indices_output;
        std::string counts_output;
        std::string status_output{"indexer_status"};
      } index_share;
      std::string filename;  // e.g. "mtp.onnx"; used by model packaging/building tools
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;
      // Empty intentionally means the head does not share the main decoder's initializers.
      std::vector<SharedInitializer> shared_initializers;
      GgufInitializers gguf_initializers;

      int num_hidden_layers{1};  // The MTP head has a single decoder layer.
      int num_key_value_heads{};
      int head_size{};

      // Name of the main decoder's hidden-states output that feeds the MTP head.
      // The main model must be exported with this output exposed (include_hidden_states).
      std::string main_hidden_states{Defaults::HiddenStatesName};

      // The head's paged cache is built from a projection of model.decoder. The head is always an
      // unquantized full-attention layer: it owns no per-token scale caches, and the projection
      // clears the target's scale name templates rather than letting the head inherit them.
      struct Inputs {
        std::string input_ids{Defaults::InputIdsName};
        std::string hidden_states{Defaults::HiddenStatesName};
        std::string attention_mask{Defaults::AttentionMaskName};
        std::string position_ids{Defaults::PositionIdsName};
        std::string rotary_position_ids;
        std::string past_key_names{Defaults::PastKeyName};
        std::string past_value_names{Defaults::PastValueName};
        std::string past_indexer_names;
        std::string past_sequence_length;
        std::string logits_indices;
      } inputs;

      struct Outputs {
        std::string logits{Defaults::LogitsName};
        std::string hidden_states{"hidden_states_out"};
        std::string present_key_names{Defaults::PresentKeyName};
        std::string present_value_names{Defaults::PresentValueName};
        std::string present_indexer_names;
      } outputs;

      bool IsEnabled() const noexcept { return enabled && !filename.empty(); }
    } mtp;

    // Qwen3.8-Flash CUDA-graph decode stack with a built-in MTP(1) self-speculative loop
    // (model.type "qwen4_graph", served by the Engine). The target session is model.decoder; the head sessions,
    // the CUDA data-plane library and the PLE table are described here. All paths are relative to the model folder.
    struct Qwen4Graph {
      struct Head {
        std::string filename_s1;  // S=1 draft graph
        std::string filename_s2;  // S=2 refeed graph
        std::optional<SessionOptions> session_options;
      } head;

      std::string plane_library;  // optional libqwen4_plane.so in the model folder; empty or missing uses onnxruntime-genai-cuda
      std::string ple_table;      // description of the host-registered FP8 PLE shards

      // Optional two-GPU pipeline execution: "d0,d1" (e.g. "1,0" runs stage 0 on GPU 1 and stage 1 on GPU 0) or "auto".
      std::string pipeline_devices;
      // Optional multi-GPU parallel execution (2..8 GPUs): "d0,d1[,d2,...]" (e.g. "0,1" or "0,1,2,3") or "auto".
      // `d0` hosts the dense backbone + KV/GDN + lm_head + dflash2 + Tier-0 MoE; `d1..dN` co-execute disjoint
      // Tier-1..N MoE experts and parallel prefill wave streaming simultaneously across all layers.
      std::string parallel_devices;
      int split_layer{0};  // 0 selects dynamic VRAM-proportional / profile-guided split; 1..L-1 forces a cut

      int kv_capacity{33028};

      bool warmup{true};  // Capture graphs at model creation and before use on a new Engine thread

      // With expert offload, the acceptance feedback caps the verify rows of the next decode cycle at the accepted length
      // plus this margin (two more when the cycle accepted every row it computed); 0 turns the feedback off. Unset:
      // ORT_QWEN4_VERIFY_ACTIVE_ROWS_MARGIN, else off with the automatic row floor and 2 with a fixed one.
      std::optional<int> verify_active_rows_margin;

      // The cost of each verify row past the first, as a fraction of a decode step that verifies one row. A step computes
      // only the drafts whose expected gain is worth it: the device selector of a DFlash2 chain and the size of a UBTree
      // tree. In [0.001, 4.095]; ORT_QWEN4_VERIFY_ROW_COST overrides it. Unset: a default for the expert placement.
      std::optional<float> verify_row_cost;

      // Rows that one target pass over several UBTree request slots verifies, in [16, 64]. Each of its slots gets an equal
      // share, from 2 rows (one draft) up to the verify width of the target. One slot always gets the full width.
      int tree_batch_rows{16};

      // Those rows go to the best draft nodes of all slots instead, up to the verify width of the target for one slot. Needs a
      // target whose stateful operators take row_offsets (metadata com.microsoft.genai.tree_row_offsets).
      bool share_tree_rows{true};

      // Keeps the shared embedding table of prefill.weights_pool in host memory, where the GPU reads the rows of a step from.
      // ORT_QWEN4_HOST_MAP_EMBED overrides it. Unset: in host memory with expert offload, else on the GPU. Can be
      // overridden per runtime profile.
      std::optional<bool> host_embedding;

      // Concurrent request slots of the Engine-hosted decode device, in [1, kMaxBatchSize]. Values above 1 need the fold
      // stack with unified fast prefill (see ValidateQwen4MultiSlotConfig).
      static constexpr int kMaxBatchSize{8};
      int max_batch_size{1};
      // Set when engine.dynamic_batching resolved to one slot and was cleared for the static Engine path, so
      // ResolveQwen4MaxBatchSize preserves that authoritative single-slot choice over model.qwen4_graph.max_batch_size,
      // search.batch_size, and ORT_QWEN4_MAX_BATCH_SIZE.
      std::optional<int> resolved_max_batch_size;

      struct Mtp {
        bool enabled{true};       // false: plain S=1 graph decode (no draft/verify)
        bool prefill_head{true};  // feed the prompt hidden rows to the head (vLLM does the same)
      } mtp;

      // Folded decode cycle (v12 stack): the MTP head lives inside the verify graph, one graph launch per cycle.
      // model.decoder is then the fold model (verify S=2 body + head + glue); head_r2 is the standalone R=2 head
      // session used for the prompt context (pair calls) and the first draft.
      struct Fold {
        bool enabled{false};
        std::optional<int> legacy_target_graph_id;
        struct HeadR2 {
          std::string filename;
          std::optional<int> legacy_graph_id;
          std::optional<SessionOptions> session_options;
        } head_r2;
      } fold;

      // Prompt ingestion. Without `enabled` the prompt is ingested by the decode graphs, `chunk` prompt tokens per
      // Engine step (an even number, so S=2 pairs stay aligned). With `enabled` it is ingested by the dense chunked
      // prefill session, `chunk` tokens per call, and its state is handed over to the packed decode state + a batched
      // KV-only head prefill. The dense/head_kv/decode sessions share one device copy of every identical initializer
      // (weights_pool, written by the package builders in tools/qwen4_graph/, e.g. build_package_engine_v12b.py).
      // `chunk` 0 selects the default of the path in use: 2048 tokens per step, 8192 per dense chunk.
      struct Prefill {
        bool enabled{false};
        int chunk{0};
        // Optional upper bound on the fast-prefill chunk (unified or separate dense/head-KV sessions). When unset, unified
        // prefill defaults to 2048 under elastic MoE offload, 4096 when kv_capacity > 65536, and 8192 otherwise, and
        // separate prefill is bounded only by kv_capacity. Can be overridden per runtime profile.
        std::optional<int> max_chunk;
        // With a value below the chunk, unified prefill halves the chunk down to this when the device memory that is free
        // does not hold the buffers of a larger one besides the KV cache of the prompt. Needs every expert on one GPU. Can be
        // overridden per runtime profile.
        std::optional<int> min_chunk;
        std::string weights_pool;  // text manifest of the shared initializers (qwen4_weights_pool 1)
        std::string constants;     // text index + binary of the QSA hand-off constants (qwen4_qsa_consts 1)
        struct Model {
          std::string filename;
          std::optional<SessionOptions> session_options;
        } dense, head_kv;
        std::vector<int> warmup_lengths{8192, 2048, 512, 128, 37};
      } prefill;

      bool IsConfigured() const noexcept {
        return !head.filename_s1.empty() || !fold.head_r2.filename.empty() || fold.enabled;
      }
    } qwen4_graph;

    // DFlash 2/DSpark block-drafter metadata. Unlike MTP the drafter is not decoder-shaped: it
    // reads the main model's auxiliary hidden states, predicts a whole block of tokens at once,
    // and returns a candidate lattice that the Engine walks greedily. model.dspark is a config
    // alias for this shared runtime.
    struct Dflash2 {
      std::string filename;  // e.g. "dflash2.onnx"
      bool is_dspark{};      // True when parsed from the model.dspark alias.
      bool is_ubtree{};      // True when parsed from the model.ubtree alias or tree_budget > 0.
      // True when parsed from the model.dspine2 alias: a drafter that reads the target's INT8 KV cache and committed
      // GDN states through its own graph inputs instead of owning a cache.
      bool is_dspine2{};
      std::optional<bool> configured_alias_is_dspark;
      std::optional<SessionOptions> session_options;
      std::optional<RunOptions> run_options;
      std::vector<SharedInitializer> shared_initializers;
      GgufInitializers gguf_initializers;

      int num_hidden_layers{};
      int num_key_value_heads{};
      int head_size{};
      int block_size{};        // Query rows per request.
      int num_draft_tokens{};  // DFlash 2 / UBTree: block_size - 1; DSpark: block_size.
      int selector_top_k{};
      int mask_token_id{};
      int sliding_window{-1};
      int tree_budget{0};               // Non-root UBTree verification nodes (0 = linear lattice walk).
      int tree_budget_multibatch{0};    // Optional smaller tree_budget when active batch > 1.
      int tree_budget_long_context{0};  // Optional tree_budget cap at long context (>= 16K); 0 = auto.
      int supertree_width{12};          // UBTree beam width per depth.
      float tree_depth_bonus{0.0f};     // Non-positive UBTree depth bonus.
      float tree_temperature{1.0f};     // Divides the edge scores that rank UBTree paths (> 1 widens the tree).
      // A sampled UBTree node's last child is drawn from the tail of its row at the turn's temperature times this.
      float tree_tail_temperature{1.0f};
      // With sampled_proposal shared_noise, the scores (log q + tree_noise_weight * noise) / tree_noise_temperature rank the
      // drafts. A weight below 1 allows for the differences between the drafter's probabilities q and the target's.
      float tree_noise_weight{0.5f};
      float tree_noise_temperature{1.1f};
      // Adaptive UBTree size (0 = off): a single request verifies its tree_budget-node tree only when the drafter
      // expects it to yield more tokens per round than its best adaptive_tree_budget nodes by more than
      // adaptive_tree_cost_ratio (> 0), the round cost of the full tree relative to the smaller one, times a margin;
      // otherwise the smaller tree.
      int adaptive_tree_budget{0};
      // Trees also draft copies of earlier text (0 = off): where the last copy_min_match tokens of a request occurred
      // before, the tokens that followed them take a branch of the tree, or the whole tree once such copies held.
      int copy_min_match{0};
      float adaptive_tree_cost_ratio{0.0f};
      // How a sampled (non-greedy) turn drafts. Greedy turns always walk the lattice greedily.
      enum class SampledProposal {
        None,         // Sampled turns decode without block drafts.
        GreedyPath,   // Greedy lattice path, verified by sampling the target and matching.
        Independent,  // Each slot sampled from its own proposal; ratio-verified.
        Lattice,      // Path sampled through the lattice at the turn's policy; ratio-verified.
        // Trees of the qwen4_graph: the target samples with noise that is a function of the position and the token, and the
        // drafter ranks its candidates with the same noise. The Engine's own trees draft as with GreedyPath.
        SharedNoise,
      };
      SampledProposal sampled_proposal{SampledProposal::Lattice};
      bool independent_sampling{};
      float sampling_temperature{0.1f};
      float sampling_top_p{0.95f};
      float sampling_min_p{0.3f};
      // Multi-request speculation (0: no limit). Above max_drafting_requests decoding requests a step drafts nothing:
      // every request verifies one row, and no request's query block runs through the drafter (with
      // context_only_steps; otherwise one borrowed block does). max_verify_rows caps the rows a step verifies over all
      // of its requests: each request drafts at most max_verify_rows / requests - 1 tokens, so a step's projections
      // stay in the short GEMV range instead of a full GEMM.
      int max_drafting_requests{};
      int max_verify_rows{};
      // A step in which no request drafts runs the drafter on the context rows alone, without a query block: the
      // drafter cache still ingests every accepted token, but the block rows' attention output, MLP, head and selector
      // run on zero rows. Needs a drafter graph whose ops accept zero block rows (ONNX Runtime's
      // VarlenCausalConvWithState with an empty batch); otherwise such a step borrows one request's query block.
      bool context_only_steps{};
      std::vector<int> aux_hidden_state_layers;

      // Name of the main decoder's auxiliary hidden-states output that feeds the drafter.
      std::string main_aux_hidden_states{"aux_hidden_states"};

      struct Inputs {
        std::string aux_hidden_states{"aux_hidden_states"};
        std::string input_ids{Defaults::InputIdsName};
        std::string embeddings{Defaults::InputsEmbedsName};
        std::string q_row_map{"q_row_map"};
        std::string qkv_row_map{"qkv_row_map"};
        std::string block_row_index{"block_row_index"};
        // Optional (LiLiCorr): packed aux_hidden_states row of each request's last context row.
        std::string anchor_row_index;
        std::string cumulative_sequence_lengths{Defaults::CumulativeSequenceLengthsName};
        std::string past_sequence_lengths{Defaults::PastSequenceLengthsName};
        std::string block_table{Defaults::BlockTableName};
        std::string attention_metadata{Defaults::AttentionMetadataName};
        std::string past_key_names{Defaults::PastKeyName};
        std::string past_value_names{Defaults::PastValueName};
        // Parsed but not yet implemented: the block drafter owns its own unquantized K/V pool, so a
        // non-empty value is rejected by ValidateDflash2ModelCompatibility rather than ignored.
        std::string past_key_scale_names;
        std::string past_value_scale_names;
      } inputs;

      struct Outputs {
        std::string candidate_ids{"draft_candidate_ids"};
        std::string scores{"draft_scores"};
        std::string present_key_names{Defaults::PresentKeyName};
        std::string present_value_names{Defaults::PresentValueName};
        std::string present_key_scale_names;
        std::string present_value_scale_names;
      } outputs;
    } dflash2;

    std::optional<Decoder> draft;

  } model;

  struct Search {
    bool do_sample{};                  // True to do randomized sampling through top_k and top_p, if false, the top logit score is chosen
    int min_length{};                  // Minimum length for final sequence length
    int max_length{};                  // If omitted or 0 in json file, will be set to model.context_length on load
    int batch_size{1};                 // Batch size of inputs. Default is 1.
    int num_beams{1};                  // 1 means no beam search.
    int num_return_sequences{1};       // Number of sequences to return after search. Default is 1.
    float repetition_penalty{1.0f};    // 1.0 means no penalty.
    int top_k{50};                     // Number of highest probability vocabulary tokens to keep for top-k-filtering that will be used by default in the generate method of the model.
    float top_p{};                     // If set to float >0 and <1, only the most probable tokens with probabilities that add up to top_p or higher are kept for generation.
    float temperature{1.0f};           // Temperature to control during generation. Default is 1.0.
    bool early_stopping{true};         // Whether to stop the beam search when at least num_beams sentences are finished per batch or not.
    int no_repeat_ngram_size{};        // If > 0, no n-gram of this size may repeat in the generated sequence. 0 disables.
    float diversity_penalty{};         // Unused param
    float length_penalty{1.0f};        // Exponential penalty to the length that is used with beam-based generation. length_penalty > 0.0 promotes longer sequences, while length_penalty < 0.0 encourages shorter sequences.
    bool past_present_share_buffer{};  // The past/present kv tensors are shared and allocated once to max_length (cuda only)
    int random_seed{-1};               // -1 = Seed with random device, otherwise use value to seed RNG
    std::optional<size_t> chunk_size;  // Chunk size for prefill chunking during context processing. If present, chunking is enabled with the chunk size > 0.
    float blank_penalty{};             // Penalty applied to blank token logits in CTC/RNNT decoding. Default 0 means no penalty.
    bool audio_interleaved{};          // LFM2-Audio: alternate text tokens and audio frames by count (interleaved mode) rather than switching on <|audio_start|>.
    float audio_temperature{1.0f};     // LFM2-Audio: temperature the audio codes are sampled with. 0 takes the most likely code.
    int audio_top_k{4};                // LFM2-Audio: number of most likely audio codes kept when sampling. 1 takes the most likely code.
  } search;

  struct Speculative {
    static constexpr int kMaxDraftTokens = 31;
    // Standalone draft-model and n-gram strategies verify at most this many drafts per round.
    static constexpr int kMaxStandaloneDraftTokens = 16;
    // Fixed proposal width when min_adaptive_k is 0. Four conservatively amortizes target
    // verification without excessive draft work; the best value depends on acceptance and EP cost.
    int max_draft_tokens{4};
    int ngram_size{};             // 0 disables n-gram decoding; 2-16 matches the last N-1 tokens.
    bool ngram_chained_lookup{};  // Refill the proposal by repeatedly looking up synthetic context.
    // 0 disables adaptation. Values 1-16 enable it and set the starting width and floor;
    // adjacent-width probes may grow the effective width up to the hard limit of 16.
    int min_adaptive_k{};
    bool cooldown{};  // Skip one speculative attempt after three zero-accept rounds.
  } speculative;

  struct Engine {
    struct DynamicBatching {
      size_t block_size{256};  // Total number of slots per block.
      // Baseline target blocks; Engine auxiliary caches share the equivalent byte budget.
      std::optional<size_t> num_blocks;
      std::optional<float> gpu_utilization_factor;           // Fraction of free GPU memory to use for key-value cache.
      std::optional<uint64_t> device_memory_budget_bytes;    // GPU sizing allowance for one CUDA Model/Engine.
      std::optional<uint64_t> device_memory_headroom_bytes;  // Additional profiled GPU memory reserved when budgeting.
      size_t media_host_bytes{512 * 1024 * 1024};            // Retained canonical inputs and preprocessing reservation.
      size_t media_device_bytes{128 * 1024 * 1024};          // Reclaimable projected image features.
      size_t max_batch_size{16};                             // Maximum batch size for dynamically batching requests.
      size_t max_scheduled_tokens{2048};                     // Maximum tokens in one dynamically batched model run.
      std::optional<bool> prefix_caching;
      std::optional<size_t> max_snapshots;  // Optional shared Engine-wide snapshot count limit.
      struct SnapshotCache {
        size_t vram_bytes{};
        size_t ram_bytes{};
        size_t disk_bytes{};
        std::string directory;
        bool explicitly_set{};
        bool Enabled() const noexcept { return vram_bytes != 0 || ram_bytes != 0 || disk_bytes != 0; }
        bool Configured() const noexcept { return explicitly_set || Enabled() || !directory.empty(); }
      } snapshot_cache;
      size_t dflash2_max_snapshots{1};  // Budget-limited windowed drafter prefix snapshots; 0 disables.
    };
    std::optional<DynamicBatching> dynamic_batching;  // Dynamic batching settings

    struct StaticBatching {
      size_t max_batch_size{4};  // Maximum batch size for static batching
    };
    std::optional<StaticBatching> static_batching;  // Static batching settings

    // Runtime-only capability flag, never parsed from genai_config.json. The Engine sets it on
    // every decoder whose packed hidden states it consumes: the target decoder feeds the MTP head,
    // and the head feeds the next link of a chained draft. Models that merely export hidden states
    // leave it false so an ordinary step does not pay for the extra output.
    bool hidden_states_output_required{};
    // Runtime-only counterpart for the auxiliary hidden states consumed by DFlash 2.
    bool aux_hidden_states_output_required{};
  } engine;  // Engine settings

  struct RuntimeProfile {
    std::string id;

    struct Eligibility {
      std::optional<uint64_t> minimum_total_device_memory_bytes;
      std::optional<uint64_t> maximum_total_device_memory_bytes;
      std::optional<uint64_t> minimum_free_device_memory_bytes;
      std::optional<uint64_t> maximum_free_device_memory_bytes;
      std::optional<uint64_t> minimum_effective_host_memory_bytes;
      std::optional<uint64_t> maximum_effective_host_memory_bytes;
      std::optional<uint64_t> minimum_available_host_memory_bytes;
      std::optional<bool> is_integrated;
    } eligibility;

    struct Overlay {
      struct Model {
        std::optional<std::string> decoder_filename;
        std::optional<std::string> embedding_filename;
        std::optional<std::string> dflash2_filename;
        std::map<std::string, std::string> dflash2_session_options;
        // Drafter settings whose best values depend on how much a verified row costs on the GPU.
        struct Dflash2 {
          std::optional<int> max_verify_rows;
          std::optional<int> max_drafting_requests;
          std::optional<int> tree_budget;
          std::optional<int> supertree_width;
          std::optional<int> adaptive_tree_budget;
          std::optional<float> adaptive_tree_cost_ratio;
          bool HasAny() const {
            return max_verify_rows || max_drafting_requests || tree_budget || supertree_width || adaptive_tree_budget ||
                   adaptive_tree_cost_ratio;
          }
        } dflash2;
        std::map<std::string, std::string> decoder_session_options;
        std::optional<Config::Model::Decoder::KvCache> decoder_kv_cache;
        std::optional<bool> mtp_enabled;
        struct Qwen4GraphPrefill {
          std::optional<int> chunk;
          std::optional<int> max_chunk;
          std::optional<int> min_chunk;
        } qwen4_graph_prefill;
        std::optional<bool> qwen4_graph_warmup;
        std::optional<float> qwen4_graph_verify_row_cost;
        std::optional<int> qwen4_graph_tree_batch_rows;
        std::optional<bool> qwen4_graph_share_tree_rows;
        std::optional<bool> qwen4_graph_host_embedding;
      } model;

      struct DynamicBatching {
        std::optional<size_t> num_blocks;
        std::optional<uint64_t> device_memory_headroom_bytes;
        std::optional<size_t> media_host_bytes;
        std::optional<size_t> media_device_bytes;
        std::optional<size_t> max_batch_size;
        std::optional<size_t> max_scheduled_tokens;
        std::optional<bool> prefix_caching;
        std::optional<size_t> max_snapshots;
        std::optional<Engine::DynamicBatching::SnapshotCache> snapshot_cache;
        std::optional<size_t> dflash2_max_snapshots;
      } dynamic_batching;

      struct Search {
        std::optional<size_t> chunk_size;
      } search;

      struct Speculative {
        std::optional<int> max_draft_tokens;
      } speculative;
    } overlay;
  };
  std::vector<RuntimeProfile> runtime_profiles;

  void AddMapping(const std::string& nominal_name, const std::string& graph_name);
  // Returns graph name and true if the nominal name is found in the mapping
  // otherwise returns the nominal name and false
  std::pair<std::string, bool> GetGraphName(const std::string& nominal_name) const;

  std::unordered_map<std::string, std::string> nominal_names_to_graph_names_;     // Mapping of nominal input/output names to graph input/output names
  std::unordered_map<std::string, std::span<const std::byte>> model_data_spans_;  // Model bytes to support loading a model from memory
  bool memory_assets_only_{};
  std::unordered_map<std::string, std::span<const std::byte>> external_data_spans_;
  std::shared_ptr<const TokenizerMemoryData> tokenizer_memory_data_;
};

// Native RGB preprocessing settings; ORT Extensions interprets the processor pipeline.
struct VisionProcessingConfig {
  std::array<float, 3> image_mean{};
  std::array<float, 3> image_std{};
  std::optional<int64_t> image_height;
  std::optional<int64_t> image_width;
};

VisionProcessingConfig LoadVisionProcessingConfig(const fs::path& path);
void LoadGgufInitializersConfig(const fs::path& path, Config::Model::GgufInitializers& v);

void SetSearchNumber(Config::Search& search, std::string_view name, double value);
void SetSearchBool(Config::Search& search, std::string_view name, bool value);
void SetSpeculativeNumber(Config::Speculative& speculative, std::string_view name, double value);
void SetSpeculativeBool(Config::Speculative& speculative, std::string_view name, bool value);
void ValidateStandaloneSpeculativeWidths(const Config::Model& model, const Config::Speculative& speculative);
// Build the decoder-model view used to run model.mtp as an internal session. The projection keeps
// the main model's device, batching and paged-attention contract, but replaces model-specific
// decoder state with the single MTP attention layer.
std::unique_ptr<Config> CreateMtpDecoderConfig(const Config& config);
// Fills unset fields of `child` session options from `parent` (providers, provider options, config entries, custom ops).
// custom_ops_library and custom_ops_libraries are inherited together only when the child sets neither; because
// custom_ops_libraries is stored as a vector, an explicit `"custom_ops_libraries": []` leaves it empty and still inherits.
void InheritSessionOptionsFromParent(const Config::SessionOptions& parent, Config::SessionOptions& child);
void ClearProviders(Config& config);
void SetProviderOption(Config& config, std::string_view provider_name, std::string_view option_name, std::string_view option_value);
void OverlayConfig(Config& config, std::string_view json);
void ValidateConfigPath(const std::string& path, std::string_view context = {});
struct RuntimeProfileDeviceFacts {
  uint64_t total_device_memory_bytes{};
  std::optional<bool> is_integrated;
  // Unset means unknown: profiles with free-memory bounds do not match.
  std::optional<uint64_t> free_device_memory_bytes;
  std::optional<uint64_t> effective_host_memory_bytes;
  std::optional<uint64_t> available_host_memory_bytes;
};
void ApplyRuntimeProfile(Config& config, RuntimeProfileDeviceFacts device);
void ApplyRuntimeProfile(Config& config, uint64_t total_device_memory_bytes);
int SafeDoubleToInt(double x, std::string_view name);
void ValidateTimestampConfiguration(const Config::Model& model);
std::optional<int> GetSegmentGapThresholdFrames(const Config::Model& model);
std::optional<int> GetSegmentGapThresholdFrames(std::optional<double> seconds, int sample_rate,
                                                int hop_length, int subsampling_factor);

// Logs a warning when the drafter's exported geometry is narrower than
// speculative.max_draft_tokens. The engine clamps to the smallest bound at dispatch rather than
// failing, so this is the only signal that a configured width will not be used. Bounds that
// depend on how the model is hosted are reported by the engine instead.
void WarnOnClampedDraftWidth(const Config& config);

// Normalizes historical casings, short aliases, and full ORT names (e.g.
// "CUDAExecutionProvider") to the canonical dispatch-table name; unknown names pass through.
std::string_view NormalizeProviderName(std::string_view name);
bool IsGraphCaptureEnabled(const Config::SessionOptions& session_options);
// A conservative count of successful runs per annotation to exclude from steady-state timing.
size_t GraphTimingWarmupRuns(const Config::SessionOptions& session_options);
// Makes the cuda provider option enable_cuda_graph follow the last ep.cuda.enable_cuda_graph config entry, the value
// IsGraphCaptureEnabled honors. The provider-bridge CUDA EP reads only the provider option, and only when it is
// appended. Returns true if an option changed.
bool SyncCudaGraphProviderOption(Config::SessionOptions& session_options);
// The cuda provider option enable_cuda_graph, or nullopt when no cuda provider options set it.
std::optional<std::string> GetCudaGraphProviderOption(const Config::SessionOptions& session_options);
bool IsMultiProfileEnabled(const Config::SessionOptions& session_options);

void SetDecoderProviderOptionsHardwareDeviceType(Config& config, std::string_view provider_name, std::string_view hardware_device_type);
void SetDecoderProviderOptionsHardwareDeviceId(Config& config, std::string_view provider_name, uint32_t hardware_device_id);
void SetDecoderProviderOptionsHardwareVendorId(Config& config, std::string_view provider_name, uint32_t hardware_vendor_id);
void ClearDecoderProviderOptionsHardwareDeviceType(Config& config, std::string_view provider_name);
void ClearDecoderProviderOptionsHardwareDeviceId(Config& config, std::string_view provider_name);
void ClearDecoderProviderOptionsHardwareVendorId(Config& config, std::string_view provider_name);

}  // namespace Generators
