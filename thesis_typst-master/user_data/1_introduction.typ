= Introduction
<sec:intro>

== Positioning

This thesis is motivated by the desire to generate unique and coherent game worlds with highly diverse and creative features, therefor it explores the idea of utilizing *Large Language Models* for adaptive environment creation in video games. Unlike other researches, which pursued the enhancement of pre-defined storyline or other narrative related topics, this work focuses to utilize LLMs in the process of dynamically generating game worlds, as well as adapting it, depending on player input. 

Recent work, such as #cite(<genie_env>) shows the capability of generative models, that are able to produce simple game environments based on pictures as input. These pictures show a drawing of an idea and how the generative model is able to transform it into a playable small scale game. This work indicates the growing aspect of Artificial intelligence in game development.

The scope of this research will be explored in Unreal Engine, but can be openly applied to any other engine as well, such as Unity, Godot or custom frameworks. Since the core communication evolves around http requests.

== Problem Statement

Games and game developers face one mutual major problem, repetitive gameplay elements. No matter how different or creative games are designed or developed, playing any game will eventually lead to the inevitable point, where gameplay elements start feeling repetitive and new content can only be created by involving game developers to develop updates and expansions. 

While there are hand-crafted game worlds and procedural algorithms, that create game environments and other gameplay related elements, they often lack true adaptiblity and uniquness when responding to player actions. The work of #cite(<genie_env>) shows a practical use case of a generational model, but the approach lacks scalability and problems like low-frame rate. Other existing research that approach the inclusion of LLMs in game development often focus on narrative and story telling related elements, such as NPCs, Quests, Dialogs, rather than continuous and dynamic adaption of game environments.

This highlights the need for further research of integrating LLMs into game development, in ways that they can either fully generate or assist on generating unique and coherent worlds in games. Success will be measured coherence, player immersion and technical performance and latency.

== Solution Approach

The following chapters of this thesis tackle main problem, how LLMs can be uitilized to assist in generating a adaptive and believable game environment, through a systematic and modular approach. First, the Design of the prototype is introduced, a chunk-based world generation pipeline that turns 4 semantic labels for chunks into full fledged configurations for each chunk of a world that is the size of 5x5 chunks.

The next chapters show how LLMs are integrated into this project with python, including terrain, biome and asset generation, while also pointing out failed approaches and practical challenges, such as latency, generation errors and costs. Followed by that, the actual implementation of the prototype in a flexible game engine setup are shown. In this case, the implementation will be showcased in Unreal Engine, but it can be applied to any game engine. Lastly, the conduction and evaluation of user tests are presented, to show how believable, consistent and immersive the generated worlds feel to players, as well as benchmark metrics and their evaluation to show the performance and efficiency of the generation system.

== Contributions

This thesis makes the following key contributions:

- *Prototype Framework*: Development of a modular, chunk-based world generation framework in Python, that integrates and utilizes LLMs into procedurally generation a game world.

- *LLM integration* Implementation of a multi-stage system, where LLMs create semantic world data in form jsons, which is then used to procedurally generate game environments.

- *Cross-Engine Applicability*: Demonstration of how the framework can be used in any engine and platforms, showing it is flexible and not dependent on Unreal Engine.

- *Evaluation of Creativity and Coherence*: Design and Execution of user tests and benchmarks to evaluate world variety, believablity, immersion, performance and efficiency.

- *Documentation of Challenges*: Identification and analysis of technical and design challenges, including, but not limited to, latency, prompt coherence and unpredicable errors, together with resulting refinements and changed direction approaches.

== Thesis Outline

The overall structure of this document is as follows:

- *Introduction*: 
    As discussed earlier, the introduction (referenced as @sec:intro) providesan overview of the topic, challenges, motivation and the scope of this research

- *Prerequisities*: 
    This section (referenced as @sec:background) covers prerequsities and fundamental knowledge relevant to the subject of this thesis.

- *Related Work*:
    The related work section (referenced as @sec:related_work) presents existing research and literature that pertains to our study.

- *Methodology*:
    In this part (referenced as @sec:methodology), we delve into the methodology employed in our research.

- *Implementation*:
    The implementation section (referenced as @sec:approach) discusses the practical implementation of our approach.

- *Results*:
    In this section, we report the results of our experiments in the section labeled @sec:results.

- *Discussion*:
    The reported results are then discussed and evaluated in this section, to show and examine possible refinements @sec:discussion

- *Conclusion*:
    Finally, we draw conclusions and summarize the key findings and contributions of this thesis in @sec:conclusion.

- *Future Work*:
    Lastly, we mention and examine the limiations of this work and possible topics and areas for future research and development.

