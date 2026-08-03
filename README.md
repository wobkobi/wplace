# wplace palette mapper

Redraws any image using only the 63 colours wplace gives you. Photos get dithered so they still
look smooth, and pixel art stays crisp. I could not find a remapper I liked, so I wrote one.

## Install

```bash
pip install -r requirements.txt
```

## Use

```bash
# dithering is decided for you: off for flat art, on for photos
python palette_map.py input.png

# force it either way
python palette_map.py input.png --dither off
python palette_map.py input.png --dither on

# a whole folder, four at a time
python palette_map.py path/to/folder/ --jobs 4
```

Saved beside the input as `<name>_wplace_new.png`, or into `--outdir`. Running it twice on a folder
is safe, since it skips its own output.

## Options

- `SRC` - an image, or a folder of images. Required.
- `--outdir PATH` - where to save. Defaults to beside the input.
- `--dither {auto,on,off}` - dithering. Default `auto`.
- `--limit [K]` - keep only the K most-used colours. Bare `--limit` picks K for you.
- `--height H` - shrink so the image is at most H pixels tall.
- `--resample {auto,nearest,bilinear,bicubic,lanczos}` - resize filter. Default `auto`.
- `--jobs N` - how many files to work on at once. Folder mode only.
- `--debug` - print an accuracy report.

## How it works

Short notes, since the reasoning lives in the code comments.

**Matching.** Colours are compared with CIEDE2000, a formula for how different two colours look to
a person, because closest in raw RGB is not closest to the eye. Three guards on top: candidates are
penalised for adding colour that was not there, two close shades are kept on separate entries so
shading does not flatten, and that second move is itself capped, since left alone it will hand a
grey a hue or turn a muted colour vivid to win on score.

**Dithering.** Mixes two palette colours in a fine pattern so the eye blends them, passing each
pixel's leftover difference to its neighbours. Picking the single nearest colour each time is not
enough, because "nearest" barely looks at hue: a dark navy's closest match is a purple, so blues
came back purple. A table therefore works out the best *pair* and ratio for every colour up front,
and the mix is laid down on a fixed checkerboard so the ratio is right over any small patch.

**Dark areas.** The maths says a near-black pixel can be colourful even when no eye could tell, and
the palette has nothing dark at those hues, so navy would come out black speckled with violet. Very
dark pixels get their invisible colour faded out and resist much brighter entries. Separately, dark
blues and greys pay a penalty for landing on purple.

**Auto dither** turns on for photos, meaning lots of distinct colours with no small handful
covering most of the image. A second test catches smooth gradients, which look like flat art by
colour count but come out as hard bands: if neighbouring pixels differ by only a little across a
decent share of the image, it dithers.

**Speed.** The tables are built once per palette and cached on disk, so every pixel is a lookup.
Dithering off is very quick on flat art, since each distinct colour is solved once; on a photo it
is the slower option, because there are hundreds of thousands of distinct colours.

## Using fewer colours

```bash
python palette_map.py input.png --limit        # pick a number for you
python palette_map.py input.png --limit 8      # exactly 8 colours
```

Colours are ranked by how much of the picture they cover, and dropped colours are reassigned to the
nearest survivor. Automatic mode keeps the fewest that still cover `COVERAGE_TARGET` of the pixels,
set in `palette_map/reduce.py`. A number you give is used as-is, within 2 and 63.

## Notes

- Transparency is kept. Only pixels that are at all visible get recoloured.
- Output is always PNG.
- Errors are raised rather than quietly saving a worse result. In folder mode the bad file is named
  and the rest carry on.
- `--debug` prints how far each pixel moved in colour. Go easy on those numbers for a dithered
  image: dithering makes single pixels deliberately wrong so a small area averages out right, so
  the score looks worse than the picture does.
- Any figures quoted in the code comments come from my own set of screenshots, sprites and photos,
  which is not included.

## Tests

```bash
python -m pytest
```

Use `python -m pytest` rather than plain `pytest`, or Python will not find the package.

## Future plans

- I might turn this into a website if i feel like it
- Actually use this to paint instead of refine this
- um idk
