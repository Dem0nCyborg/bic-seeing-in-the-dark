# Demo script: Seeing in the Dark (about 3 minutes)

A walkthrough of the live demo for the instructor. Every result on screen is computed live by
the trained seed-0 models on the laptop CPU. The featured examples were picked from the
evaluation (`runs/*/preds.npz`) and re-checked through the app, so they behave as described
below. A backup recording of this walkthrough is `demo_walkthrough.mp4` (see the README).

## Before you start (once, a few minutes before)

1. Open a terminal in the repo, activate the environment and start the app:
   `conda activate bic`, then `python -m demo.app`. A browser tab opens at http://127.0.0.1:7860.
   It runs offline; Wi-Fi can be off.
2. Make the browser window full screen. Leave the app on the **Live comparison** tab with
   **MNIST digits** selected (the default).

## Walkthrough

| Time | Click | What happens | What to say |
|---|---|---|---|
| 0:00 | Nothing yet | The page shows a handwritten 9 at **10 photons** per pixel. | "Night images are not just dark, they are grainy: few photons arrive, so the image is mostly noise. We simulate that with a photon-noise model. Left: the clean digit, what a fixed-exposure camera sees (almost black), and the photon counts after auto-exposure." |
| 0:20 | Look at the three model cards | **P1 Standard SNN: 7 (Wrong)**, **P4 Retina SNN: 9 (Correct)**, **P5 CNN: 7 (Wrong)**. | "Three trained models see the same noisy image: a standard spiking network with ideal auto-exposure, our retina-inspired spiking network, and a conventional CNN. Each card shows what the model receives, its answer with the top three probabilities, where it looked (Grad-CAM), its spikes and an *estimated* energy." |
| 0:40 | Drag the **Light level** slider to **Clean**, then back to **10** | All three say 9 in clean light; at 10 photons P1 and P5 switch to 7. | "In good light they all agree. Dimming the light is what breaks the standard models on this image." |
| 0:55 | **Featured examples** → "Retina SNN right, standard SNN wrong · 1 photon + read noise" | A digit 1 at **1 photon** with sensor read noise. P1 says **8**, P4 says **1**, P5 says **8**. | "Now one photon per pixel, plus the electronic read noise every real sensor adds." |
| 1:05 | Untick **Read noise**, then tick it again | Without read noise all three say 1; with it P1 and P5 say 8 and P4 still says 1. | "With pure photon noise all three cope. Read noise is what breaks auto-exposure: it fills the dark background with fake signal. The retina front end divides each pixel by the brightness around it, so it keeps the contrast." |
| 1:20 | Scroll to **Inside the retina front end** and **Output spikes over time** | Local adaptation, ON cells and OFF cells for P4; spike rasters for P1 and P4. | "This is the retina model: local light adaptation, then ON and OFF centre-surround cells that respond to edges. Below, each row is one class neuron over 25 time steps; the class that fires most is the answer." |
| 1:40 | Dataset → **Fashion-MNIST**; Featured → "Both SNNs right, CNN wrong · 10 photons" | An ankle boot. P1 and P4 say **Ankle boot**, P5 says **Sandal**. | "On clothing, the clearest effect is between spiking and non-spiking models: the CNN is best in full light but falls apart sooner in the dark." |
| 1:55 | **Light sweep** tab → **Run the light sweep** | A grid of the boot at all 8 light levels for each model and a confidence-vs-light chart (under 2 seconds). | "Here is the same image at every light level. Watch where each model's line drops." |
| 2:15 | Back to **Live comparison**; Featured → "Standard SNN right, retina SNN wrong · 10 photons" | A pullover: P1 right, P4 wrong. | "To be fair, the retina model does not always win. Single images are noisy, so the real answer is in the averages over 10,000 test images." |
| 2:30 | **Results** tab | Findings, the key-numbers table and Figs 3, 5, 6. | "Over the full test sets: normalization is essential; the retina front end matches ideal auto-exposure without being told the light level, but does not beat it; spiking models degrade more gently than the CNN; with read noise the retina helps most, 53% versus 19% for the standard SNN on MNIST at 1 photon; and by our energy estimate these small spiking networks are not cheaper than the CNN." |
| 2:55 | End | | "Every number here comes from the committed results, and the energy figures are estimates, not hardware measurements." |

## If there is time

- **Draw a digit** (MNIST): draw a large digit in the middle of the black pad and dim the light.
- **Every model wrong · clean light**: an image all four models misread even in full light, to show
  the models' limits honestly.
- **Resample noise**: draws a new noisy image and new spikes, so answers near the threshold can change.
- **Add P6 retina CNN**: the same retina front end as P4 without spikes (the RQ3 comparison).

## If something goes wrong

- The page does not open: check the terminal for the URL and open http://127.0.0.1:7860 by hand.
  If port 7860 is busy: `python -m demo.app --port 7861`.
- Anything else: play the backup recording `demo_walkthrough.mp4`.
