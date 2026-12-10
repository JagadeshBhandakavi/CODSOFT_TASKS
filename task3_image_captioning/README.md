# Task 3 — Image captioning

Turns a photo into one English sentence.

## Run

```bash
python caption.py --image ../samples/portrait.jpg
python caption.py --image ../samples/portrait.jpg --json
```

From the repository root:

```bash
python task3_image_captioning/caption.py --image samples/portrait.jpg
```

## The two engines

### classic (default, no download)

This is the encoder-decoder idea built by hand:

1. **Encoder** — the image becomes numbers: three dominant colours from
   k-means, brightness, saturation, a colourfulness score, edge density, and
   the share of sky, clouds, greenery and water. A Haar cascade counts faces.
2. **Decoder** — a small grammar turns those numbers into a sentence, for
   example: `A photo of a person in soft light, surrounded by green plants,
   with mostly black and pale yellow tones, natural in colour, and a busy,
   detailed composition.`

It is honest: it describes colour, light and scene type. It cannot name an
object such as "a dog" or "a bicycle", because that needs a trained model.

### blip (optional, best quality)

A pretrained transformer captioner (Salesforce BLIP) that names objects.

```bash
pip install torch transformers
python caption.py --image photo.jpg --engine blip
```

The first run downloads about 1 GB of weights. It needs a machine with numpy
and torch, and Python 3.9+.

## Files

- `caption.py` — features, grammar and both engines.
- `../samples/` — sample photos. Add your own photo as `portrait.jpg`.
