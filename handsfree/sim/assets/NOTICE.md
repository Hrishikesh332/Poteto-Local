# Third-party assets

The home simulator downloads these assets on demand (`python -m homesim.assets`, `python -m homesim.library`) into `sim/assets/vendor/`, which is not committed. Every download is pinned by SHA-256 (`homesim/assets.py`, `homesim/library.lock.json`).

## Robot model: MuJoCo Menagerie (Apache-2.0)

- SO-101 arm (`robotstudio_so101`) from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101) at commit `3abca2e302625cec9429c49806121ea2855cef81`. License: Apache License 2.0 (the `LICENSE` file is fetched with the model).

## Poly Haven models and textures (CC0 1.0)

From [Poly Haven](https://polyhaven.com), released under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) (public domain; attribution is not required, authors are credited here anyway). Models are fetched as glTF at 1k and converted by `homesim/library.py`: node transforms baked in, rotated from Y-up to Z-up, split into one OBJ per material, base-colour maps only (re-encoded as PNG, 512 or 1024 px), `potted_plant_01` simplified.

### Models

| Asset | Poly Haven page | Authors | License |
|---|---|---|---|
| Sofa 02 (`sofa_02`) | https://polyhaven.com/a/sofa_02 | Kirill Sannikov | CC0 1.0 |
| Modern Coffee Table 01 (`modern_coffee_table_01`) | https://polyhaven.com/a/modern_coffee_table_01 | Amin | CC0 1.0 |
| Modern Wooden Cabinet (`modern_wooden_cabinet`) | https://polyhaven.com/a/modern_wooden_cabinet | Patrik Pangerl | CC0 1.0 |
| Television 01 (`Television_01`) | https://polyhaven.com/a/Television_01 | Gabriel Radić | CC0 1.0 |
| Classic Console 01 (`ClassicConsole_01`) | https://polyhaven.com/a/ClassicConsole_01 | Kirill Sannikov | CC0 1.0 |
| Arm Chair 01 (`ArmChair_01`) | https://polyhaven.com/a/ArmChair_01 | Kirill Sannikov | CC0 1.0 |
| Potted Plant 01 (`potted_plant_01`) | https://polyhaven.com/a/potted_plant_01 | Rico Cilliers | CC0 1.0 |
| Potted Plant 02 (`potted_plant_02`) | https://polyhaven.com/a/potted_plant_02 | Rico Cilliers | CC0 1.0 |
| Wooden Table 02 (`wooden_table_02`) | https://polyhaven.com/a/wooden_table_02 | Serhii Khromov | CC0 1.0 |
| Dining Chair 02 (`dining_chair_02`) | https://polyhaven.com/a/dining_chair_02 | James Ray Cock | CC0 1.0 |
| Wooden Bowl 01 (`wooden_bowl_01`) | https://polyhaven.com/a/wooden_bowl_01 | Oliver Harries | CC0 1.0 |
| Electric Stove (`electric_stove`) | https://polyhaven.com/a/electric_stove | Kuutti Siitonen | CC0 1.0 |
| Vintage Electric Kettle (`vintage_electric_kettle`) | https://polyhaven.com/a/vintage_electric_kettle | SV Garip | CC0 1.0 |
| Gothic Bed 01 (`GothicBed_01`) | https://polyhaven.com/a/GothicBed_01 | Kirill Sannikov | CC0 1.0 |
| Classic Nightstand 01 (`ClassicNightstand_01`) | https://polyhaven.com/a/ClassicNightstand_01 | Kirill Sannikov | CC0 1.0 |
| Drawer Cabinet (`drawer_cabinet`) | https://polyhaven.com/a/drawer_cabinet | Ulan Cabanilla | CC0 1.0 |
| Wicker Basket 02 (`wicker_basket_02`) | https://polyhaven.com/a/wicker_basket_02 | Kuutti Siitonen | CC0 1.0 |
| Metal Office Desk (`metal_office_desk`) | https://polyhaven.com/a/metal_office_desk | Ulan Cabanilla | CC0 1.0 |
| Wooden Bookshelf Worn (`wooden_bookshelf_worn`) | https://polyhaven.com/a/wooden_bookshelf_worn | Ulan Cabanilla | CC0 1.0 |
| Desk Lamp Arm 01 (`desk_lamp_arm_01`) | https://polyhaven.com/a/desk_lamp_arm_01 | Kuutti Siitonen, Yann Kervran | CC0 1.0 |
| Classic Laptop (`classic_laptop`) | https://polyhaven.com/a/classic_laptop | Arrangemonk | CC0 1.0 |
| Wall Clock (`wall_clock`) | https://polyhaven.com/a/wall_clock | PierreB3D | CC0 1.0 |
| Hanging Picture Frame 01 (`hanging_picture_frame_01`) | https://polyhaven.com/a/hanging_picture_frame_01 | James Ray Cock | CC0 1.0 |
| Hanging Picture Frame 02 (`hanging_picture_frame_02`) | https://polyhaven.com/a/hanging_picture_frame_02 | James Ray Cock | CC0 1.0 |
| Food Apple 01 (`food_apple_01`) | https://polyhaven.com/a/food_apple_01 | Oliver Harries | CC0 1.0 |
| Lemon (`lemon`) | https://polyhaven.com/a/lemon | Kuutti Siitonen | CC0 1.0 |
| Food Lime 01 (`food_lime_01`) | https://polyhaven.com/a/food_lime_01 | Oliver Harries | CC0 1.0 |
| Food Kiwi 01 (`food_kiwi_01`) | https://polyhaven.com/a/food_kiwi_01 | Oliver Harries | CC0 1.0 |
| Rubber Duck Toy (`rubber_duck_toy`) | https://polyhaven.com/a/rubber_duck_toy | Plat251 | CC0 1.0 |
| Digital Wrist Watch (`digital_wrist_watch`) | https://polyhaven.com/a/digital_wrist_watch | Adrian C | CC0 1.0 |
| Bleach Bottle (`bleach_bottle`) | https://polyhaven.com/a/bleach_bottle | James Ray Cock | CC0 1.0 |
| Book Encyclopedia Set 01 (`book_encyclopedia_set_01`) | https://polyhaven.com/a/book_encyclopedia_set_01 | John Malcolm | CC0 1.0 |
| Throw Pillows 01 (`throw_pillows_01`) | https://polyhaven.com/a/throw_pillows_01 | Serhii Khromov | CC0 1.0 |
| Modern Ceiling Lamp 01 (`modern_ceiling_lamp_01`) | https://polyhaven.com/a/modern_ceiling_lamp_01 | James Ray Cock | CC0 1.0 |
| Industrial Pipe Lamp (`industrial_pipe_lamp`) | https://polyhaven.com/a/industrial_pipe_lamp | Mateusz Sadek | CC0 1.0 |
| Ceiling Fan (`ceiling_fan`) | https://polyhaven.com/a/ceiling_fan | Ulan Cabanilla | CC0 1.0 |
| Security Camera 01 (`security_camera_01`) | https://polyhaven.com/a/security_camera_01 | Alexander Otterbeck, Yann Kervran | CC0 1.0 |
| Mantel Clock 01 (`mantel_clock_01`) | https://polyhaven.com/a/mantel_clock_01 | Rico Cilliers, Yann Kervran | CC0 1.0 |
| Television 02 (`television_02`) | https://polyhaven.com/a/television_02 | Benny Weimer | CC0 1.0 |

### Surface textures (diffuse map only)

| Role | Texture | Poly Haven page | Authors | License |
|---|---|---|---|---|
| `floor_wood` | Wood Floor (`wood_floor`) | https://polyhaven.com/a/wood_floor | Dimitrios Savva | CC0 1.0 |
| `floor_tiles` | Interior Tiles (`interior_tiles`) | https://polyhaven.com/a/interior_tiles | Charlotte Baglioni | CC0 1.0 |
| `floor_carpet` | Polar Fleece (`polar_fleece`) | https://polyhaven.com/a/polar_fleece | Rico Cilliers, colormass | CC0 1.0 |
| `floor_study` | Laminate Floor 02 (`laminate_floor_02`) | https://polyhaven.com/a/laminate_floor_02 | Charlotte Baglioni, Dario Barresi | CC0 1.0 |
| `wall` | White Stucco (`white_stucco`) | https://polyhaven.com/a/white_stucco | Amal Kumar | CC0 1.0 |
| `counter_top` | Granite Tile 03 (`granite_tile_03`) | https://polyhaven.com/a/granite_tile_03 | Charlotte Baglioni | CC0 1.0 |
| `cabinet_wood` | Kitchen Wood (`kitchen_wood`) | https://polyhaven.com/a/kitchen_wood | Rob Tuytel | CC0 1.0 |
| `rug` | Wool Boucle (`wool_boucle`) | https://polyhaven.com/a/wool_boucle | Rico Cilliers, colormass | CC0 1.0 |
| `metal` | Blue Metal Plate (`blue_metal_plate`) | https://polyhaven.com/a/blue_metal_plate | Rob Tuytel | CC0 1.0 |
| `outdoor` | Leafy Grass (`leafy_grass`) | https://polyhaven.com/a/leafy_grass | Charlotte Baglioni | CC0 1.0 |
| `tv_picture` | Kiara 1 Dawn (`kiara_1_dawn`) HDRI, tonemapped JPG cropped to 16:9 (centre (0.5, 0.48), 0.22 of the panorama width) at 1024x576 px | https://polyhaven.com/a/kiara_1_dawn | Greg Zaal | CC0 1.0 |

## Google Scanned Objects (CC-BY 4.0)

Meshes and textures from the Google Scanned Objects dataset, as packaged for MuJoCo in [kevinzakka/mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c) at commit `6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c` (the OBJ and PNG files are CC-BY 4.0; that repository's MJCF files are MIT and are not used). License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Changes made here: the OBJ is re-exported (same geometry, triangles, Z-up metres) and the texture is downscaled to 512 px PNG.

| Asset | Source | License |
|---|---|---|
| Cole Hardware Mug Classic Blue (`Cole_Hardware_Mug_Classic_Blue`) | https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models/Cole_Hardware_Mug_Classic_Blue | CC-BY 4.0 |
| Room Essentials Mug White Yellow (`Room_Essentials_Mug_White_Yellow`) | https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models/Room_Essentials_Mug_White_Yellow | CC-BY 4.0 |
| Beta Glucan (`Beta_Glucan`) | https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models/Beta_Glucan | CC-BY 4.0 |
| Lovable Huggable Cuddly Boutique Teddy Bear Beige (`Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige`) | https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models/Lovable_Huggable_Cuddly_Boutique_Teddy_Bear_Beige | CC-BY 4.0 |

Citation:

> Laura Downs, Anthony Francis, Nate Koenig, Brandon Kinman, Ryan Hickman, Krista Reymann,
> Thomas B. McHugh, Vincent Vanhoucke. "Google Scanned Objects: A High-Quality Dataset of 3D Scanned
> Household Items." arXiv:2204.11918, 2022. https://arxiv.org/abs/2204.11918

MuJoCo packaging: Kevin Zakka, "Scanned Objects MuJoCo Models", 2022, https://github.com/kevinzakka/mujoco_scanned_objects. Not affiliated with Google Research.


## Appliance models from Sketchfab (CC-BY 4.0)

3D models published on [Sketchfab](https://sketchfab.com) by their authors under the [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) licence, downloaded as binary glTF from the Objaverse mirror on Hugging Face ([allenai/objaverse](https://huggingface.co/datasets/allenai/objaverse) at revision `d77892b9b88fbd7967754d6f022fe8fe2bec15a9`, no account needed); each licence was read from that object's Objaverse metadata. Not endorsed by the authors. Changes made by `homesim/library.py` for every model: converted to one OBJ per material and moving part (doors, screen...), rotated to Z-up with the front towards -Y, uniformly scaled to the size below and recentred, base-colour images only (PNG, 512 or 1024 px), other changes listed per model.

| Key | Title | Author | Source | License | Size here (m, W x D x H) | Other changes |
|---|---|---|---|---|---|---|
| `fridge` | "Candy CCOLS 5142 WH" | [InvrsionAdmin](https://sketchfab.com/inVRsionAdmin) | https://sketchfab.com/3d-models/8e1fddb38fa8400c9fcc784abe29aaaa | CC-BY 4.0 | 0.687 x 0.766 x 1.800 | scaled to 1.8 m tall (x1.26; the real appliance is about 1.43 m) |
| `flat_tv` | "LED TV Flat Screen" | [Andrej Grave](https://sketchfab.com/andrej.grave) | https://sketchfab.com/3d-models/138bc44effa14a9aba42f365abf2b4fe | CC-BY 4.0 | 1.200 x 0.131 x 0.759 | screen re-mapped to show `tv_picture` (the original screen image is not used) |
| `front_door` | "House Door" | [Mário Mendes](https://sketchfab.com/mariomendesdeveloper) | https://sketchfab.com/3d-models/8082816a90904e76b45bc6751435412b | CC-BY 4.0 | 1.060 x 0.143 x 2.242 | back-face handle replaced by a mirror copy of the front handle (the original sat at the hinge edge) |
| `microwave` | "Hamilton Beach 1.1 Stainless Steel Microwave" | [Full Quest](https://sketchfab.com/fullquest) | https://sketchfab.com/3d-models/cb6ddf30023c480fb0476fc96af00504 | CC-BY 4.0 | 0.517 x 0.372 x 0.302 | - |
| `washing_machine` | "Washer Dryer Machine" | [rhcreations](https://sketchfab.com/rhcreations) | https://sketchfab.com/3d-models/8358b47f171d43e98f473083ce55b36e | CC-BY 4.0 | 0.650 x 0.675 x 0.850 | - |
| `light_switch` | "Light Switch" | [Avot](https://sketchfab.com/avot) | https://sketchfab.com/3d-models/808c3de4dd874fc1b67ff15cd2645555 | CC-BY 4.0 | 0.070 x 0.015 x 0.114 | - |
| `robot_vacuum` | "Robot vacuum Cleaner Rob-vac" | [darkfrei](https://sketchfab.com/darkfrei) | https://sketchfab.com/3d-models/7d904c05d4204d19a2940d9d6f21ef8d | CC-BY 4.0 | 0.340 x 0.328 x 0.088 | - |

## LeKiwi mobile base (Apache-2.0)

- `lekiwi_base`: visual meshes (base plates, drive-motor mounts, ST3215 servos, hubs, 4" omni wheels, battery) and their placement from the LeKiwi base in the XLeRobot MuJoCo model, [Vector-Wangel/XLeRobot](https://github.com/Vector-Wangel/XLeRobot/tree/7af6d56384391a04f5e9ec4978639eb59c0bf113/simulation/mujoco) at commit `7af6d56384391a04f5e9ec4978639eb59c0bf113` (`simulation/mujoco/xlerobot.xml`, body `base_plate_layer1-v5-1` and its subtree). The LeKiwi hardware design is [SIGRobotics-UIUC/LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi). Both repositories are licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0); neither has a NOTICE file. Changes made here: only the base subtree is used (no arms, head or cart), meshes are placed at joint angle 0, welded, coloured, simplified to fit the 150k-triangle budget and written as OBJ.
