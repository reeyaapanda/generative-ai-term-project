"""Builds the TARGET voice for kNN-VC: the Piper text-to-speech voice reads ~60 varied sentences
(~4-5 minutes of speech). kNN-VC later borrows sound snippets from these recordings.

Runs offline (the Piper voice was downloaded by setup_projects_2_and_5.py).
    python build_target_voice.py
"""
import os
import wave

from piper_tts import PiperVoice

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE = os.path.join(HERE, "models", "en_US-lessac-medium.onnx")
OUT = os.path.join(HERE, "target_voice")

# Original, phonetically varied sentences (lots of different vowels and consonants).
SENTENCES = """
The quick brown fox jumps over the lazy dog near the riverbank.
She sells fresh vegetables at the market every Thursday morning.
A gentle breeze carried the smell of rain across the valley.
Please remember to bring your umbrella and a warm jacket tomorrow.
The orchestra played a cheerful tune while the children danced.
My grandmother keeps a small garden full of tomatoes and herbs.
We watched the bright orange sunset from the top of the hill.
The new library opens at nine and closes at six in the evening.
He poured a cup of hot chocolate and sat beside the fireplace.
Thousands of birds flew south as the autumn leaves began to fall.
Could you explain how the machine sorts the letters so quickly?
The museum displays ancient coins, jewelry, and painted pottery.
Our flight was delayed because of heavy fog at the airport.
Judges praised the young chef for her creative vegetable soup.
The puppy chased a yellow ball across the freshly cut grass.
Every scientist must check the results twice before publishing them.
A loud thunderclap startled everyone sitting on the porch.
Which route is shorter, the highway or the road through the village?
The sculptor shaped the wet clay into a graceful swan.
Zebras and giraffes gathered around the shallow watering hole.
I usually read a few pages of a novel before going to sleep.
The engineer measured the bridge carefully with a laser tool.
Fresh bread from the bakery filled the whole street with its aroma.
They hiked for hours through thick forest to reach the waterfall.
Wash the dishes, sweep the floor, and then take out the trash.
The professor answered every question with patience and humor.
A tiny boat drifted slowly toward the distant lighthouse.
Jasmine and roses bloom beautifully in the early summer.
The detective noticed a muddy footprint beside the window.
Our team practiced every evening to prepare for the final match.
Shiny pebbles glittered at the bottom of the clear stream.
Mix the flour, sugar, and eggs until the batter is smooth.
The festival ended with fireworks that lit up the whole sky.
Voices echoed loudly through the empty stone hallway.
Few people know that octopuses have three hearts and blue blood.
The farmer woke before dawn to feed the cows and chickens.
Quietly, the cat crept along the fence toward the sparrow.
This puzzle has a thousand pieces, and most of them are blue.
The pilot announced that we would land in about twenty minutes.
Warm sunlight poured through the kitchen window onto the table.
Hundreds of volunteers helped clean the beach on Saturday.
The violinist bowed deeply as the audience applauded.
Ice cream melts quickly on a hot and humid afternoon.
He borrowed a ladder to fix the broken gutter on the roof.
The map showed a hidden trail leading up to the old castle.
Bright red apples hung heavily from the branches of the tree.
Please speak slowly and clearly so everyone can understand you.
The scientist observed the cells through a powerful microscope.
Rivers wind their way through mountains before reaching the sea.
Our neighbor plays the piano beautifully every Sunday afternoon.
A sudden gust of wind blew the papers off the desk.
The bakery sells croissants, muffins, and cinnamon rolls.
Stars twinkled above the quiet desert after midnight.
Grab a pencil and write your name at the top of the page.
The athletes stretched their muscles before the long race began.
Owls hunt silently at night using their excellent hearing.
The train rattled over the tracks as it crossed the old bridge.
Children laughed and splashed in the cool water of the pool.
The artist mixed blue and yellow paint to make a vivid green.
Thank you for listening, and have a wonderful day.
""".strip().splitlines()


def main():
    os.makedirs(OUT, exist_ok=True)
    voice = PiperVoice.load(VOICE)
    total = 0.0
    for i, text in enumerate(SENTENCES):
        path = os.path.join(OUT, f"{i:03d}.wav")
        with wave.open(path, "wb") as wf:
            voice.synthesize_wav(text, wf)
        with wave.open(path) as wf:
            total += wf.getnframes() / wf.getframerate()
    print(f"Wrote {len(SENTENCES)} clips, {total/60:.1f} minutes of target speech, to {OUT}")


if __name__ == "__main__":
    main()
