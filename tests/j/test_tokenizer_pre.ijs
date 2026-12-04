NB. ================================================================
NB. BPE Pre-tokenizer Test Suite
NB. Tests: the word rules chosen by tokenizer.ggml.pre (qwen2, llama3, gpt2)
NB. The expected pieces are what llama.cpp's regexes give (llama-vocab.cpp).
NB. End to end, the tokenizer passes llama.cpp's own tokenizer tests
NB. models/ggml-vocab-qwen2.gguf and ggml-vocab-llama-bpe.gguf (.inp/.out).
NB. ================================================================
coclass 'inference'
load './tokenizers/tokenizer_gpt2.ijs'
load './tests/j/test_harness.ijs'
load './tests/j/pm_fixture.ijs'

NB. x = <pre; text>, y = expected boxed pieces (a one-letter piece may be an atom)
check_pieces =: 4 : 0
  pre =. > 0 { x
  text =. , > 1 { x
  got =. pre bpe_pre_tokenize text
  msg =. pre , ': ' , (text -. LF) , ' -> ' , ": # y
  assert_test ((got -: , ,&.> y) *. text -: ; got) ; msg
)

e_acute =: 195 169 { a.
half =: 194 189 { a.   NB. the fraction sign one half, a \p{N}

test_qwen2_rule =: 3 : 0
  section_header 'qwen2 rule'
  ('qwen2' ; 'visit example.com') check_pieces 'visit' ; ' example' ; '.com'
  ('qwen2' ; 'print(x)') check_pieces 'print' ; '(x' ; ')'
  ('qwen2' ; 'First.' , LF , LF , 'Second') check_pieces 'First' ; ('.' , LF , LF) ; 'Second'
  ('qwen2' ; 'Dear John,' , LF , 'thanks') check_pieces 'Dear' ; ' John' ; (',' , LF) ; 'thanks'
  ('qwen2' ; 'I''M here') check_pieces 'I' ; '''M' ; ' here'
  ('qwen2' ; 'It costs 25') check_pieces 'It' ; ' costs' ; ' ' ; '2' ; '5'
  ('qwen2' ; ' ') check_pieces < ' '
  ('qwen35' ; 'self.name = name') check_pieces 'self' ; '.name' ; ' =' ; ' name'
  ''
)

test_llama3_rule =: 3 : 0
  section_header 'llama3 rule'
  ('llama-bpe' ; 'Hello, world!') check_pieces 'Hello' ; ',' ; ' world' ; '!'
  ('llama-bpe' ; 'wait!!!') check_pieces 'wait' ; '!!!'
  ('llama-bpe' ; 'a   b') check_pieces 'a' ; '  ' ; ' b'
  ('llama-bpe' ; 'caf' , e_acute , ' au lait') check_pieces ('caf' , e_acute) ; ' au' ; ' lait'
  ('llama-bpe' ; '12345') check_pieces '123' ; '45'
  ('llama-bpe' ; '''tis the season') check_pieces '''t' ; 'is' ; ' the' ; ' season'
  ('llama-bpe' ; 'end.' , LF , LF , 'Next') check_pieces 'end' ; ('.' , LF , LF) ; 'Next'
  ('llama-bpe' ; ' ') check_pieces < ' '
  ('dbrx' ; 'f(x)') check_pieces 'f' ; '(x' ; ')'
  ('lfm2' ; '!') check_pieces < '!'
  ''
)

test_gpt2_rule =: 3 : 0
  section_header 'gpt2 rule (smollm)'
  ('smollm' ; 'Hello, world!') check_pieces 'Hello' ; ',' ; ' world' ; '!'
  ('smollm' ; 'visit example.com') check_pieces 'visit' ; ' example' ; '.' ; 'com'
  ('smollm' ; 'It costs 25') check_pieces 'It' ; ' costs' ; ' ' ; '2' ; '5'
  ('smollm' ; 'it''s') check_pieces 'it' ; '''s'
  ('smollm' ; '') check_pieces ''
  ('smollm' ; '4 ' , half , ' months') check_pieces '4' ; ' ' ; half ; ' months'
  ''
)

test_tokenizer_pre =: 3 : 0
  init_counters ''
  echo '========================================'
  echo 'BPE Pre-tokenizer Test Suite'
  echo '========================================'

  test_qwen2_rule ''
  test_llama3_rule ''
  test_gpt2_rule ''

  show_summary 1

  ''
)

pm_start 1e8

test_tokenizer_pre 0

pm_report ''
