# 3-minute video and booth script

**0:00–0:20, the hook.** Open the old 2D CoolPath. "This picks the shadiest walk using a tree-canopy map.
But shade moves, and this map doesn't."

**0:20–0:50, the 3D twin.** Open CoolPath 3D on kit_0c1ece (134 Street). "This is Neara's LiDAR. No model
was trained. The map picked 5 example voxels each for ground, tree and building, and the 96-D features did
the rest, 87% right against the hidden labels." Press **Play the day** and watch the shadows sweep across.

**0:50–1:40, the question.** Type: *"Shadiest walk from 6441 to 6543 at 6:30 pm on 15 July?"* The agent
finds both addresses, works out the sun for Surrey, and runs the ray-caster. Read out the table: the 2D
canopy route has 211 m in sun, the 3D route 92 m. "The old app sends you to the tree side, which is the
sunny side at this hour."

**1:40–2:10, the audit.** *"Which side of 6491 gets afternoon sun in summer?"* It gives a N/E/S/W table.
Then drag the clock to 9 am and back to show it.

**2:10–2:50, where it breaks.** Show `screens/failures_92avenue_1830.png`. Powerlines match the tree
exemplars, so they cast fake stripes of shade. Scrambled trees grow on roofs. Shade from outside the tile is
missing when the sun is low.

**2:50–3:00, close.** "Zero training, five examples per class, one LLM, and shade that knows what time it is."

At the booth: if the Wi-Fi or the API is down, **click two spots on the ground**. Routing works without the LLM.
