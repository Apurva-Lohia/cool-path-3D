# CoolPath 3D: where is the shade, right now?

CoolPath 3D is a shade engine that knows what time it is. You ask "what's the shadiest way from A to B at 3:30 pm
in July?" or "which side of this house gets afternoon sun?". An LLM agent turns the question into calls on a 3D
sun-and-shadow engine. The engine runs on Neara's voxel features and the OpenStreetMap layer, with **no trained
head**: the voxel classes come from 5 exemplar voxels per class that are picked using the map.

It grew out of CoolPath, a 2D shade router I built (GeoPandas, PostGIS, A* on a tree-canopy map). The 2D version
counts you as in shade whenever a tree crown is above you. That's only true near noon. In the afternoon the shade
falls metres away from the tree, and buildings cast shade too. CoolPath 3D shows the difference.

## How it works

1. **Sun.** NOAA solar equations for Surrey, BC (49.19° N, where the DALES data comes from). `north.csv` turns
   compass directions into each tile's randomly rotated x/y frame.
2. **Few-shot classes, zero training.** Using only the map and the geometry:
   - *building*: voxels more than 2.5 m up, at least 2 m inside an OSM building outline. The outline is shrunk
     because OSM can be 1 to 2 m off.
   - *ground*: low voxels inside road corridors.
   - *tree*: voxels 4 to 20 m up, at least 4 m from any building.

   It takes 5 typical voxels from each group as exemplars. Every voxel then gets the class of the most similar
   exemplar mean, by cosine similarity in the 96-D feature space. On train tiles the labels are used **only to
   score** this step.
3. **Shadows.** Voxels go into a 0.5 m grid. Buildings are solid, filled from the ground up to the roof. Tree
   crowns let about 28% of the light through per 0.5 m. Rays start 1.5 m above the ground (head height) and
   march toward the sun.
4. **Questions.**
   - Shadiest route: Dijkstra on the street and path grid, where cost = length × (1 + 3 × sunlight). It is
     compared with the shortest route and with the 2D canopy route.
   - Sunlight audit: direct sun on the N/E/S/W sides of a building over a day, or the shadiest or sunniest spot
     in a park.
5. **The LLM agent** (Claude, tool use) finds places in the map and turns times into dates. It picks the tool
   and explains the answer. For questions outside the tools, it can write and run Python against the tile.

## Run it

```bash
pip install -r requirements.txt
ant auth login            # or set ANTHROPIC_API_KEY
python -m coolpath3d.server --kit C:/data/neara-kit --tile kit_0c1ece
# open http://localhost:8000. Drag the clock and watch the shadows move, then ask a question.
```

Command line only: `python -m coolpath3d.agent --kit C:/data/neara-kit --tile kit_0c1ece "..."`

## The three views

Switch at the top of the page. The time, the date and the route are shared by all three.

- **Map**: flat street map with the shade on it.
- **LiDAR scan**: the voxels themselves.
- **Walk**: a miniature town you can walk through. Trees, buildings, cars and hedges are small models placed and
  sized from the scan, and the sun casts their shadows at the chosen time.

| Key | What it does |
|---|---|
| W A S D | walk (you can't walk through walls, cars or trunks) |
| drag, or ← → (or Q E) | turn; drag up and down to look up and down |
| Shift | run (twice the speed set with the Speed slider) |
| mouse wheel | move the camera closer or further |
| C | see through your character's eyes, and back |
| V | look from above; click the ground there to move, press W to walk again |

Pick who you are on the right: Mum, Dad, Grandma, Grandpa, Girl, Boy or the Dog (`web/family.js`). The rest of the
family walks behind you, and "Bring everyone" turns them off.

The town is alive by day (`web/neighbours.js`): people take the trash out, walk dogs, push a pram, jog, cycle, mow,
water the garden, chat, play football and buy lemonade from a girl's stand. Cars drive the mapped streets, stop for
people and wait behind the school bus while it drops children off. They wave when you come close. When the sun gets low
everyone goes home, and the windows and street lamps light up. "Neighbours" turns them off. They are invented, like the
flowers, grass and lamps (`web/scenery.js`), and they never change the routes or the shade numbers.
 If a computer draws the town slowly, the view lowers its
own sharpness until it is smooth.

The models (`coolpath3d/miniature.py`) use the same few-shot classes, not the labels. Cars add one more few-shot step:
5 car-sized blobs are the exemplars, and every voxel with similar features is a vehicle.

| Tile | Labelled cars with a model within 2 m | Labelled trees with a model within 3 m | Model shade agrees with the engine (July, 9:00 to 18:30) |
|---|---|---|---|
| kit_0c1ece | 93 of 101 (117 models) | 69 of 122 (163 models) | 83 to 86% |
| kit_3f9b24 | 62 of 69 (75 models) | 89 of 140 (168 models) | 83 to 86% |

The routes and percentages always come from the LiDAR shade engine. The Walk view's shadows come from the models, so
they can differ at the edges. House colours, windows, doors and car colours are made up. Trees that the dataset
dropped onto a roof are left out, and trees or cars in the middle of a road are where the dataset put them.

## How well it works (train tiles, labels used only to check)

| Tile | Few-shot class accuracy | Ground IoU | Tree IoU | Building IoU | Shade map agrees with label-based shade (18:30) |
|---|---|---|---|---|---|
| kit_0c1ece (134 Street) | 0.87 | 0.85 | 0.58 | 0.86 | 92% |
| kit_3f9b24 (92 Avenue) | 0.88 | 0.85 | 0.66 | 0.83 | 94% |

134 Street, 15 July, 18:30, sun 24° up from the west:

| Route | Length | Metres in direct sun |
|---|---|---|
| Shortest | 235 m | 124 m |
| 2D canopy (the old CoolPath idea) | 272 m | **211 m** |
| 3D shade (CoolPath 3D) | 243 m | **92 m** |

The 2D route goes to the side of the street with more trees. At 18:30 that is the sunny side, so it ends up with
more sun than doing nothing at all.

## Where it fails

See `screens/failures_*.png`.

- **Powerlines become fake shade.** The few-shot step has no "wire" class, so powerline voxels match the *tree*
  exemplars. On 92 Avenue they cast long thin stripes of shade that don't exist (the blue diagonal lines). About
  6% of the ground is wrongly called shaded on both tiles, and most of that comes from wires, hedges and
  parked trucks.
- **Thin and partial tree crowns.** Tree IoU is only 0.58 to 0.66: sparse crowns and low shrubs over 0.5 m are
  confused with each other.
- **The map and the LiDAR disagree.** OSM outlines line up with the LiDAR to within about 0.5 m here, but on
  92 Avenue 8 LiDAR buildings have no OSM outline and one OSM outline has no building. Routes snap to OSM
  streets, so a missing path is a missing route.
- **Scrambled objects.** DALES 2 moves trees between tiles: 8,578 tree voxels on 134 Street sit over a building
  footprint, as if growing on a roof. The engine casts their shade faithfully, which is right for the data but
  wrong for the real street.
- **Low sun and the tile edge.** Before about 7 am and after 7 pm the shadows are longer than the distance to
  the tile edge, so shade from outside the 250 m tile is missing and the edges look too sunny.
- **Made-up physics.** Canopy lets 28% of the light through per 0.5 m (a guess). Buildings are solid from the
  ground to the roof, so carports and overhangs are wrong.
- **Head height only.** "In sun" means direct sun at 1.5 m. There is no diffuse light, no heat from surfaces
  and no wind.

## Credits

Point clouds and labels: DALES 2 (Bendjilali et al.) and DALES (Varney et al.), MIT. Map: © OpenStreetMap
contributors, ODbL. three.js (MIT) is vendored in `web/vendor`.
