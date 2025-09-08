= Prerequisites
<sec:background>

To be able to follow the contents of this thesis readers should be familiar with several core concepts that are considered a basis for the work done. While basics of computer science and porgramming are assumed to be of known knowledge for the reader, certain parts require more than the basics and a more focused introduction to build a common ground.

== Large Language Models

First, basic knowledge of *Large Language Models (LLMs)* is required. Readers should be familiar with how these LLMs operate, how they generate text or strucutured data, some experience in utilizing them and also know their strengths and limitations, when it comes to applying them outside of the casual text chats. This background knowledge will be particularly important when discussing how LLMs can be implemented into game development projects.

Following listing shows a simple code snippet with an API call to a LLM, in this case Chat GPT from OpenAI:

#figure(
  ```py
from openai import OpenAI

client = OpenAI()

response = client.chat.completions.create(
    model="gpt-5",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Describe a medieval forest clearing."}
    ]
)

print(response.choices[0].message.content)

```
,caption: [Simple API call to OpenAI to get a response from the LLM])

The code in the listing above would result in a reply and printed output such as:

``` small clearing bathed in dappled sunlight, surrounded by tall oaks and pines, with moss-covered stones hinting at forgotten ruins.```

== Procedural Content Generation

Second, a good understanding of *Procedural Content Generation (PCG)* is necessary. How algorithms generate certain data, how these can be transformed to height maps and then further to actual meshes in order to visualize them in form of game environments, such as terrain, biomes, or structures and how they differ from manually created worlds. Readers should be familiar with most basic concepts and techniques, like noise functions and modular world design to strengthen the comprehension of the prototype developed for this thesis.

The thesis does not delve deep into the exact algorithm, but uses noise functions to generate height maps, a lit of decimal values the represent the unscaled height of a point on the mesh, which are then transformed to actual meshes in Unreal Engine. @fig:noise_example demonstrates a simplified approach to get a terrain mesh by using a perlin nosie function in Unreal Engine.

#figure(
  image("../figures/noise_terrain_example_1.png"),
  caption: [Example of a basic terrain mesh created with a noise function in Unreal Engine]
)<fig:noise_example>

== Game Engines

Finally, readers should be familiar with the concept of *modern game engines*. This thesis presents a prototype programmed in Python, that is used to generate worlds and render them in Unreal Engine. Each game engine has its own unique features, but common principles, like asset handling, scene composition and integration of external tools can be applied to a lot of other game engines, such as Unity and Godot and are sufficient for understanding the practical implementation later presented in this thesis.

These prerequisities should help readers get a understanding of applied topics in this thesis and approach the following chapters with the necessary background, but identify areas where further reading may be useful as well.

@tab:gameengines shows a list of popular Game Engines and some properties of each.

#figure(
    table(
        columns: 4,
        align: (left, left, left, left),
        [*Engine*], [*Primary Language(s)*], [*Strengths*], [*Licensing Model*],

        [Unreal Engine], [C++, Blueprints], [High-end graphics, industry standard, strong integrations], [Free, royalty after revenue],

        [Unity], [C\#], [Cross-platform, large ecosystem, asset store], [Subscription tiers],

        [Godot], [GDScript,#linebreak()Extensions for almost any programming language], [Lightweight, open-source, strong 2D & 3D support], [MIT License (open source)],

        [CryEngine], [C++], [Photorealistic rendering, advanced visuals, AAA projects], [Royalty-based],

        [Source], [C++, Lua (mods)], [Strong modding community, used in Half-Life, Portal, CS], [Free for mods, licensed for commercial],

        [RPG Maker], [Ruby, JavaScript], [Specialized for 2D RPGs, very beginner-friendly], [Commercial license, per version]
    ),
    caption: [Overview of selected modern game engines and their characteristics],
)<tab:gameengines>

== Trellis

_Trellis_ is a tool for creating 3D models based on images or text prompts. The _Trellis_ repository offers a range of powershell scripts, including one that starts a WebUI, that lets users upload one or several picture of their choosing and let trellis run locally to generate a 3D model.

@fig:trellis_web shows the web application with an example of a tree with sports balls as leaves and how it transforms it to a 3D model. It is barely visible, but the resulting 3D model has a fading black backsite, which can be avoided by providing more pictures from different perspectives.

#figure(
  image("../figures/trellis_web_ui.png"),
  caption: [Trellis WebUI]
)<fig:trellis_web>