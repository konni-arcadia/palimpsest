# Recipe: a local translation model

Palimpsest translates with Claude through the Anthropic API. It can also send part of the work to
a small model running on a machine of yours: no API call for those screens, about 0.5 s instead
of 3 s. This page explains how to set that up. Palimpsest neither ships nor downloads the model:
you fetch it yourself and accept its license.

## What it does, and what it does not

- It does not replace Claude: it only takes screens Claude has taught it to read, so Palimpsest
  still needs an API key or a subscription.
- The **local tier** only takes a screen when every new block on it is read exactly by the game's
  glyph table. That table is learnt from the API's readings while the tier is on, so the local
  model serves nothing for the first few dozen screens of a game.
- It helps on games written in fixed-pitch kana. It does nothing on games full of kanji.
- Its translations are plainer than the API's and overrun their room more often (they are then
  drawn in a narrower font, or asked again once).
- Anything it is unsure of goes to the API. A screen it does not answer within a second goes to
  the API too. When it cannot be reached, or after three slow answers in a row, the tier rests
  for 30 s, and the in-game indicator shows NETWORK or TOO SLOW on the next screen.

## What you need

- A machine with a GPU, on your local network: the "GPU machine" below. It can be the one you
  play on. Measured on an NVIDIA RTX 2080 Ti (11 GB).
- [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, built or downloaded for
  that machine (CUDA build for an NVIDIA card).
- A model in GGUF format. The one measured is **Gemma 4 E4B, instruction-tuned, 4-bit
  (Q4_K_M)**: a file named like `gemma-4-E4B-it-Q4_K_M.gguf`, from Hugging Face. Read Google's
  Gemma terms before you use it. Qwen 3.5 9B also works, a little slower and weaker in French.

Measured on 50 screens (RTX 2080 Ti, 4-bit, from the exact text): Gemma 4 E4B gave 36 usable
translations of 50 in English and 31 in French, in 1.09 s at the median.

## 1. Start the model on the GPU machine

```sh
llama-server -m <models>/gemma-4-E4B-it-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 --port 8081 --jinja
```

`-ngl 99` puts the whole model on the GPU. Once it is loaded (about 10 s),
`curl http://127.0.0.1:8081/health` answers `ok`.

## 2. Reach it from the machine that runs Palimpsest

Pick one.

**An SSH tunnel** (nothing listens on the network). From the Palimpsest machine:

```sh
ssh -L 8092:127.0.0.1:8081 <user>@<gpu-machine> llama-server -m <models>/gemma-4-E4B-it-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 --port 8081 --jinja
```

The address is then `http://127.0.0.1:8092`. Closing the SSH session stops the model.

**On your private network, with a key.** On the GPU machine, write a long random key in a file
and start the server with it:

```sh
llama-server -m <models>/gemma-4-E4B-it-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 --host 0.0.0.0 --port 8081 --jinja --api-key-file <key file>
```

Open port 8081 to your private network only, never to the internet. The address is then
`http://<gpu-machine>:8081`, and the key goes in Palimpsest's settings (below).

## 3. Turn it on in Palimpsest

- In `.env`: `PALIMPSEST_LOCAL_URL=<the address>`, and `PALIMPSEST_LOCAL_KEY=<the key>` if you
  used one. Both can also be set on the settings page ("Local model address", and the key in the
  keys section).
- Start the server with `--memory <folder>` (the glyph table is kept beside the translation
  memory), and tick **Local model** on the settings page, or add `--local` to the command line.

The journal marks each screen the local model translated, and the trace says why a screen did not
go to it.

## Stopping it

Stop `llama-server` on the GPU machine, or close the SSH tunnel. Palimpsest goes on with the API
alone; the indicator shows NETWORK every time the tier tries again and finds it gone.
