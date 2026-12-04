NB. ================================================================
NB. LLM Inference — Addon Entry Point (model-agnostic)
NB. Usage (after ./scripts/install_local.sh):
NB.   load 'llm/inference'
NB.   llm =. load_gguf_to_llm_inference_ '/path/to/model.gguf'
NB.   result =. llm infer_simple_inference_ 'hello world'        NB. greedy defaults
NB.   generated =. llm generate_simple_inference_ ('hello world' ; 20)
NB.   sampled =. llm infer_inference_ ('hello world' ; <1.0 ; 64 ; 0.95 ; 0.001)
NB. ================================================================

coclass 'inference'

NB. Output control (9!:37): raise the session's max line length from the
NB. 256 default so long generation answers aren't chopped with "...".
NB. y = <eol; max_line_len; max_lines_before; max_lines_after>.
9!:37 (0 1000000 0 222)

NB. Needs J 9.8 and a data/dict addon that has the jsymbol class (1.1.4 or
NB. newer): the tokenizers keep their vocabulary in one. J 9.7 stops at
NB. data/dict 1.1.3, and loading a model there ends in
NB. |value error: create__w  (issue #11). Say what is missing instead.
require 'data/dict'
check_runtime =: 3 : 0
  if. 3 ~: 4!:0 <'create_jsymbol_' do.
    this =. ({.~ i.&'/') 9!:14 ''
    msg =. 'llm/inference needs J 9.8 and the data/dict addon 1.1.4 or newer (class jsymbol); this is ' , this , '.'
    msg =. msg , ' In J 9.8: load ''pacman'' then ''install'' jpkg ''data/dict'''
    msg 13!:8 ] 10
  end.
  ''
)
check_runtime ''

require 'llm/inference/gguf/gguf'
require 'llm/inference/gguf/quant_tables'
require 'llm/inference/gguf/quant'
require 'llm/inference/kernels/jfloat'
require 'llm/inference/tokenizers/tokenizer_llama3'
require 'llm/inference/util/kv_cache'
require 'llm/inference/util/session'
require 'llm/inference/util/sampler'
require 'llm/inference/util/models'

NB. Default arch: gemma3. The other arch modules (models/llama.ijs,
NB. models/qwen2.ijs) load separately; the generic entry below selects the
NB. arch-specific loader by reading the model's GGUF header, so load order
NB. no longer matters.
require 'llm/inference/models/gemma3'

NB. Chat-template inference (Phase 1.1): renders per-arch chat templates,
NB. tokenizes with special-token encoding, generates until per-arch stop tokens.
require 'llm/inference/util/chat'

NB. ---- Architecture detection from GGUF header ----
NB. Reads the 'general.architecture' KV string. Known: gemma3 | llama | qwen2 | qwen3.
NB. (jforc Ch 30: this check happens once, at load time — playsound-style.)
NB. y = <path; raw> — the mapped raw (mapped once by load_gguf_to_llm).
detect_arch =: 3 : 0
  raw =. > 1 { y
  kv_result =. parse_kv_pairs_raw raw
  'general.architecture' kv_string kv_result
)

NB. ---- Generic model loader: detect arch -> arch-specific loader ----
NB. Loads the GGUF, finds its architecture, hands off to that arch's loader,
NB. then maps the generic infer/generate entry points onto the arch's verbs —
NB. so the inference path has no per-call dispatch. The llm noun carries its
NB. arch at index 11 (llm_arch) and the chat template at index 10 (llm_ct_tmpl).
NB. The file is memory-mapped ONCE here (mmap_gguf); detect_arch and the
NB. arch loader parse from the mapped raw. The mapping is unmap'd after
NB. load (one model per load) — the llm noun never holds the mapped-raw ref,
NB. so unmap frees it.
NB. ---- Real GGUF chat-template (stored in the llm dict member ct_tmpl) ----
NB. Each arch loader extracts tokenizer.chat_template and stores it in the llm
NB. dict ('' = none). ct_vars/ct_tools are per-session (session fields 2/4),
NB. reset per call.

load_gguf_to_llm =: 3 : 0
  NB. Accept a model spec (catalog id / HF path / URL / ~models path) or a
  NB. plain filesystem path; model_path downloads to ~user/models if needed.
  y =. model_path y
  raw =. mmap_gguf y
  arch =. detect_arch (y ; raw)
  select. arch
  case. 'gemma3' do.
    require 'llm/inference/models/gemma3'
    llm =. gem3_load (y ; raw)
  case. 'llama' do.
    require 'llm/inference/models/llama'
    llm =. llama_load (y ; raw)
  case. 'qwen2' do.
    require 'llm/inference/models/qwen2'
    llm =. qw2_load (y ; raw)
  case. 'qwen3' do.
    require 'llm/inference/models/qwen3'
    llm =. qw3_load (y ; raw)
  case. 'qwen35' do.
    require 'llm/inference/models/qwen35'
    llm =. qw35_load (y ; raw)
  case. 'granite' do.
    require 'llm/inference/models/granite'
    llm =. granite_load (y ; raw)
  case. 'ernie4_5' do.
    require 'llm/inference/models/ernie'
    llm =. ernie_load (y ; raw)
  case. 'lfm2' do.
    require 'llm/inference/models/lfm2'
    llm =. lf2_load (y ; raw)
  case. do.
    echo 'load_gguf_to_llm: unknown architecture: ', arch
    raw =. ''
    unmap_gguf ''
    return.
  end.
  NB. One model per load: the mapping is load-time only. The llm noun never
  NB. holds a mapped-raw ref, so unmap frees it.
  raw =. ''
  unmap_gguf ''
  NB. Convert the arch-built 12-element boxed list + arch to a NAMED DICT
  NB. (named-member access via the llm_* accessors; flexible — adding a member
  NB. never shifts indices). Boxed values, multi-put (the single-key put path
  NB. is broken in this J9.8 build).
  llm =. llm , <arch
  llm =. llm , '' ; '' ; ''   NB. ct_caps + ct_tool_ex + lf2_conv placeholders (lazily filled)
  p =. 3 2 $ ('keytype' ; 'boxed' ; 'valuetype' ; 'boxed' ; 'initcapacity' ; 16)
  d =. dict_new 'hash concurrent' ,&< p
  keys =. 'path' ; 'ti' ; 'default_params' ; 'tokenizer' ; 'mi' ; 'kv_cache' ; 'tds' ; 'all_tensors' ; 'block_data' ; 'kv_data' ; 'stop_tokens' ; 'ct_tmpl' ; 'arch' ; 'ct_caps' ; 'ct_tool_ex' ; 'lf2_conv'
  (llm) put__d keys
  llm =. d
  NB. Bind the mirror kv globals from the dict's per-model cache config (fresh
  NB. cache per model load — no clobber across models; the mirror is the hot path).
  llm_kv_bind llm
  NB. lfm2 is lazily required (only for the lfm2 arch), so bind its conv mirror
  NB. only when the loaded arch is lfm2; other arches have no conv state.
  if. 'lfm2' -: arch do. llm_lf2_bind llm end.
  d
)

NB. ---- Dyadic infer/generate: canonical boxed form ----
NB. infer/generate/infer_simple/generate_simple are the GENERIC verbs
NB. (util/chat.ijs) — they read the arch from the llm dict, so load_gguf_to_llm
NB. only loads the arch module (for its forward verbs), no per-arch re-map.
NB. ---- Simple wrappers: default greedy/top-p params ----
NB. llm infer_simple text            |  llm generate_simple (text ; n)
