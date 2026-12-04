NB. ================================================================
NB. GPT-2 byte-level BPE tokenizer (SmolLM2, Qwen2/3, etc.)
NB. Uses PCRE regex for pre-tokenization (J regex library, system/main/regex.ijs)
NB. tokenizer.ggml.model = "gpt2" / "whitespace" / "hybriddna"
NB. ================================================================
coclass 'inference'
require 'regex'
require 'data/dict'   NB. jsymbol (symbol datatype replaced the s: foreign in J9.8)
require 'llm/inference/gguf/gguf'
require 'llm/inference/tokenizers/tokenizer_llama3'
require 'llm/inference/util/llm_core'   NB. dict_probe (dual-mode dict/index access)

NB. ---- GPT-2 byte-level BPE regex (smollm main pattern, PCRE \p{L}/\p{N}/\s) ----
ap =: 39 { a.   NB. apostrophe char (avoids single-quote literal escaping fragility)
gpt2_regex =: ap , 's|' , ap , 't|' , ap , 're|' , ap , 've|' , ap , 'm|' , ap , 'll|' , ap , 'd| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)'

NB. ---- Word rules of the other BPE pre-tokenizers, copied from llama.cpp ----
NB. (llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN2 / QWEN35 / LLAMA3.) They differ
NB. from the GPT-2 rule: any one sign joins the letters after it ('.com', '(x'),
NB. a sign takes the line ends after it ('.' , LF , LF is one word), digits come
NB. one (qwen) or up to three (llama3) at a time, contractions match in any case.
NB. (*UCP) makes \s match Unicode whitespace, as llama.cpp's does.
contr_regex =: '(?:' , ap , '[sS]|' , ap , '[tT]|' , ap , '[rR][eE]|' , ap , '[vV][eE]|' , ap , '[mM]|' , ap , '[lL][lL]|' , ap , '[dD])'
qwen2_regex =: '(*UCP)' , contr_regex , '|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+'
qwen35_regex =: '(*UCP)' , contr_regex , '|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+'
llama3_regex =: '(*UCP)' , contr_regex , '|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+'

NB. ---- bytes<->unicode tables (GPT-2 byte encoding) ----
NB. Match llama.cpp's unicode_utf8_to_byte_map (unicode.cpp:172), NOT OpenAI's
NB. bytes_to_unicode. llama.cpp treats byte 160 (0xA0) and 173 (0xAD) as CONTROL
NB. bytes (not identity), so the byte-encoded codepoints run 0..323 (not 0..321):
NB.   identity bytes 33..126, 161..172, 174..255 -> cpt = b
NB.   control bytes 0..32             -> cpt = 256 + b
NB.   control bytes 127..160          -> cpt = 289 + (b-127)   (289..322)
NB.   control byte 173                -> cpt = 323
NB. The OpenAI scheme maps 160..255 identity and 127..159 control, which breaks
NB. vocab tokens whose byte-encoded piece contains codepoints 322/323 (e.g.
NB. qwen3.5 tokens like `ł`/`Ń` decode to bytes 0xA0/0xAD).
gpt2_build_tables =: 3 : 0
  cpt_tab =. 256 $ 0
  cpt_tab =. (33 + i. 94) (33 + i. 94)} cpt_tab
  cpt_tab =. (161 + i. 12) (161 + i. 12)} cpt_tab
  cpt_tab =. (174 + i. 82) (174 + i. 82)} cpt_tab
  cpt_tab =. (256 + i. 33) (i. 33)} cpt_tab
  cpt_tab =. (289 + i. 34) (127 + i. 34)} cpt_tab
  cpt_tab =. 323 (173)} cpt_tab
  byte_tab =. 324 $ _1
  byte_tab =. (33 + i. 94) (33 + i. 94)} byte_tab
  byte_tab =. (161 + i. 12) (161 + i. 12)} byte_tab
  byte_tab =. (174 + i. 82) (174 + i. 82)} byte_tab
  byte_tab =. (i. 33) (256 + i. 33)} byte_tab
  byte_tab =. (127 + i. 34) (289 + i. 34)} byte_tab
  byte_tab =. 173 (323)} byte_tab
  (<cpt_tab) , (<byte_tab)
)

NB. ---- Build tokenizer from GGUF KV pairs ----
NB. y = kv_result = <kvs_flat; raw_bytes; count; kv_end_offset>
NB. Returns 10-element boxed: <vocab; bos_id; eos_id; sym_vocab; sym_merges; cpt_tab; byte_tab; specials; pre; sym_dict>
build_gpt2_tokenizer =: 3 : 0
  kvs =. > 0 { y
  raw =. > 1 { y
  tk_tokens =. 'tokenizer.ggml.tokens' kv_string_array (<kvs) , (<raw)
  if. 0 = # tk_tokens do.
    return. <'' , <0 , <0 , <'' , <'' , <'' , <'' , <'' , <'' , <''
  end.
  vocab =. tk_tokens
  bos_id =. 'tokenizer.ggml.bos_token_id' kv_uint (<kvs) , (<raw)
  if. bos_id <: 0 do. bos_id =. 0 end.
  eos_id =. 'tokenizer.ggml.eos_token_id' kv_uint (<kvs) , (<raw)
  if. eos_id <: 0 do. eos_id =. 2 end.
  merges =. 'tokenizer.ggml.merges' kv_string_array (<kvs) , (<raw)
  NB. initcapacity must exceed puts — the dict addon's resize (16!:_8) is
  NB. broken in j9.8-beta. Size above vocab+merges so we never resize.
  sd =. ('hash' ; <((('keytype') ; 'boxed') ,: (('initcapacity') ; (2 * ((# vocab) + (# merges)))))) conew 'jsymbol'
  put__sd vocab
  put__sd merges
  sym_vocab =. get__sd vocab
  sym_merges =. get__sd merges
  sym_dict_g =: sd   NB. global dict for gpt2_merge (a list+object can't be combined via ;/,)
  tables =. gpt2_build_tables 0
  cpt_tab =. > 0 { tables
  byte_tab =. > 1 { tables
  NB. Special tokens: markers used by the model's chat template (llama.cpp
  NB. splits on specials via tokenizer.ggml.token_type; we scope to the
  NB. template's markers to keep tokenize fast). Store at index 8.
  tmpl =. 'tokenizer.chat_template' kv_string (<kvs) , (<raw)
  specials =. template_markers tmpl
  specials =. specials #~ specials e. vocab   NB. keep only real vocab entries
  vb =. <vocab
  bb =. <bos_id
  eb =. <eos_id
  tb =. <tk_len
  sv =. <sym_vocab
  sm =. <sym_merges
  ct =. <cpt_tab
  bt =. <byte_tab
  sp =. <specials
  NB. Pre-tokenizer name (llama-bpe = llama3 regex pre; else gpt2 regex pre).
  NB. Stored at index 9 so gpt2_tokenize can dispatch on it — the llama arch
  NB. module covers both SmolLM2 (pre 'smollm') and Llama-3.2 (pre 'llama-bpe').
  pre =. 'tokenizer.ggml.pre' kv_string (<kvs) , (<raw)
  pr =. <pre
  sd2 =. <sd
  vb , bb , eb , sv , sm , ct , bt , sp , pr , sd2
)

NB. ---- Tokenizer field accessors ----
tokenizer_vocab_g  =: >@(0&{)
tokenizer_bos_g    =: >@(1&{)
tokenizer_eos_g    =: >@(2&{)
tokenizer_symv     =: >@(3&{)   NB. vocab symbols
tokenizer_symm     =: >@(4&{)   NB. merge symbols (rank = index)
tokenizer_cpt      =: >@(5&{)   NB. byte->codepoint table
tokenizer_byte     =: >@(6&{)   NB. codepoint->byte table
tokenizer_specials_g =: >@(7&{)  NB. special-token marker strings (boxed)
tokenizer_pre_g      =: >@(8&{)  NB. pre-tokenizer name ('llama-bpe' or gpt2-style)
tokenizer_sym_dict_g =: >@(9&{)  NB. jsymbol dict for runtime symbol lookup

NB. ---- Input accessors ----
input_llm  =: >@(0&{)
input_text =: >@(1&{)
input_data =: >@(1&{)

NB. ---- LLM field accessor ----
NB. llm is now a named dict — query the tokenizer member by name.
llm_tokenizer =: 3 : 0
  'found v' =. 'tokenizer' dict_probe y
  if. found do. v return. end.
  > 3 { v
)

NB. ---- Split mapped string into single-char strings (utf-8 aware) ----
gpt2_chars =: 3 : 0
  s =. y
  if. 0 = # s do. return. '' end.
  bytes =. a. i. s
  n =. # bytes
  res =. ''
  i =. 0
  while. i < n do.
    b =. i { bytes
    if. b < 128 do. ln =. 1
    elseif. b < 224 do. ln =. 2
    elseif. b < 240 do. ln =. 3
    else. ln =. 4
    end.
    res =. res , <(ln {. i }. s)
    i =. i + ln
  end.
  res
)

NB. ---- Map raw piece bytes -> GPT-2 unicode string ----
NB. x = cpt_tab, y = piece text
gpt2_map_bytes =: 4 : 0
  bytes =. a. i. y
  cpt =. x {~ bytes
  8 u: 4 u: cpt
)

NB. ---- BPE merge: greedily merge lowest-rank adjacent pairs ----
NB. x = sym_merges (merge symbol numbers), y = boxed list of char strings.
NB. The jsymbol dict is a global (sym_dict_g) set at build time.
gpt2_merge =: 4 : 0
  merges =. x
  sd =. sym_dict_g
  syms =. y
  n =. # syms
  while. 1 < n do.
    best =. _1
    bestr =. 1e9
    i =. 0
    while. i < n - 1 do.
      l =. > i { syms
      r =. > (i+1) { syms
      merge_str =. l , ' ' , r
      idx =. merges i. get__sd <merge_str
      if. idx < # merges do.
        if. idx < bestr do.
          bestr =. idx
          best =. i
        end.
      end.
      i =. i + 1
    end.
    if. best = _1 do. break. end.
    merged =. (> best { syms) , > (best+1) { syms
    syms =. (<merged) (best)} syms
    syms =. ((best+1) {. syms) , ((best+2) }. syms)
    n =. # syms
  end.
  syms
)

NB. ---- Cut text by a regex: the matches in order, text between them kept ----
NB. x = regex, y = text -> boxed pieces (their join is y)
regex_pieces =: 4 : 0
  seg =. y
  if. 0 = # seg do. '' return. end.
  ms =. x rxmatches seg
  if. 0 = {. $ ms do. (, <seg) return. end.
  n_ms =. {. $ ms
  ms2 =. (n_ms , 2) $ , ms   NB. rows of <start;len>
  pieces =. ''
  last =. 0
  k =. 0
  while. k < n_ms do.
    row =. k { ms2
    st =. 0 { row
    ln =. 1 { row
    if. st > last do. pieces =. pieces , <(st - last) {. last }. seg end.
    pieces =. pieces , <(ln {. st }. seg)
    last =. st + ln
    k =. k + 1
  end.
  if. last < # seg do. pieces =. pieces , <((# seg) - last) {. last }. seg end.
  pieces
)

NB. ---- Pre-tokenizer: isolate digits individually, then regex-split with gaps ----
NB. llama.cpp's smollm rule: "\p{N}" first (any Unicode digit, also a fraction
NB. sign), then the GPT-2 regex on what lies between.
gpt2_pre_tokenize =: 3 : 0
  parts =. '\p{N}' regex_pieces y
  pieces =. ''
  i =. 0
  while. i < # parts do.
    part =. > i { parts
    if. 0 < # '\p{N}' rxmatches part do.
      pieces =. pieces , <part
    else.
      pieces =. pieces , gpt2_regex regex_pieces part
    end.
    i =. i + 1
  end.
  pieces
)

NB. ---- Pre-tokenizer dispatch on tokenizer.ggml.pre ----
NB. x = pre name, y = text -> boxed pieces. Names as llama.cpp groups them;
NB. anything else takes the GPT-2 rule with single digits (smollm).
bpe_pre_tokenize =: 4 : 0
  select. x
  case. 'llama-bpe';'dbrx';'lfm2' do. llama3_regex regex_pieces y
  case. 'qwen2';'deepseek-r1-qwen' do. qwen2_regex regex_pieces y
  case. 'qwen35' do. qwen35_regex regex_pieces y
  case. do. gpt2_pre_tokenize y
  end.
)

NB. ---- Tokenize text ----
NB. y = <llm; text>; returns boxed token-id list
gpt2_tokenize =: 3 : 0
  llm_data =. input_llm y
  text =. input_text y
  tokenizer =. llm_tokenizer llm_data
  sym_vocab =. tokenizer_symv tokenizer
  sym_merges =. tokenizer_symm tokenizer
  sd =. tokenizer_sym_dict_g tokenizer
  cpt_tab =. tokenizer_cpt tokenizer
  byte_tab =. tokenizer_byte tokenizer
  specials =. tokenizer_specials_g tokenizer
  
  NB. Split out special-token markers (chat template markers) first; tokenize
  NB. the text segments with the normal BPE path, splice the marker IDs.
  if. 0 < # specials do.
    segs =. specials split_specials text
  else.
    segs =. <text
  end.
  
  tokens =. ''
  si =. 0
  while. si < # segs do.
    seg =. > si { segs
    if. (specials i. <seg) < # specials do.
      tokens =. tokens , <(sym_vocab i. get__sd <seg)
    else.
      NB. Pre-tokenizer dispatch on the GGUF's tokenizer.ggml.pre.
      pre =. tokenizer_pre_g tokenizer
      pieces =. pre bpe_pre_tokenize seg
      NB. llama.cpp's ignore_merges (llama3 group, not dbrx): a word that is
      NB. itself in the vocab is that token; merges are not run on it.
      whole_word =. (<pre) e. 'llama-bpe';'lfm2'
      i =. 0
      while. i < # pieces do.
        piece =. > i { pieces
        if. 0 < # piece do.
          word =. cpt_tab gpt2_map_bytes piece
          chars =. gpt2_chars word
          if. whole_word *. (sym_vocab i. get__sd <word) < # sym_vocab do.
            syms =. <word
          else.
            syms =. sym_merges gpt2_merge chars
          end.
          j =. 0
          while. j < # syms do.
            ss =. > j { syms
            idx =. sym_vocab i. get__sd <ss
            if. idx < # sym_vocab do.
              tokens =. tokens , <idx
            else.
              c2 =. gpt2_chars ss
              k =. 0
              while. k < # c2 do.
                cs =. > k { c2
                i2 =. sym_vocab i. get__sd <cs
                if. i2 < # sym_vocab do. tokens =. tokens , <i2
                else. tokens =. tokens , <0
                end.
                k =. k + 1
              end.
            end.
            j =. j + 1
          end.
        end.
        i =. i + 1
      end.
    end.
    si =. si + 1
  end.
  tokens
)

NB. ---- Detokenize: token ids -> text ----
NB. y = <llm; tokens>
gpt2_detokenize =: 3 : 0
  llm_data =. input_llm y
  tokens_boxed =. input_data y
  tokens =. > tokens_boxed
  if. 0 = # $ tokens do. tokens =. <tokens end.
  tokenizer =. llm_tokenizer llm_data
  vocab =. tokenizer_vocab_g tokenizer
  byte_tab =. tokenizer_byte tokenizer
  result =. ''
  i =. 0
  while. i < # tokens do.
    tid =. > i { tokens
    ts =. > tid { vocab
    if. 0 < # ts do.
      cpts =. 3 u: 7 u: ts   NB. decode mapped unicode -> integer codepoints
      bytes =. byte_tab {~ cpts
      result =. result , (a. {~ bytes)
    end.
    i =. i + 1
  end.
  result
)
