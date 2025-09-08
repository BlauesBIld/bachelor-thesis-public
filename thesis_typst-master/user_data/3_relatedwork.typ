= Related Work
<sec:related_work>

Utilizing generative AI and procedural content generation is a fast expanding area of research in recent years, with multiple and different approaches exploring how artificial inteligence models can generate or assist in generating coherent, engaging and adaptive game environments. The following review of prior related works highlights how this works extends and differs from existing research approaches.

== Procedural Generation fo Virtual worlds

Procedural content generation (PCG) is an actively researched topic in game development. Its interest emerges from everywhere, industry, academia and players who just want to have unique game experiences anytime they play games. Therefor do game developers continually seek methods and combinations of algorithms to creative expansive, unique and cost-efficient game worlds. This desire for fresh experiences acts as the foundation of motivation in PCG, from early dungeon crawlers, like _Rogue_ to modern large-scaled environments producing games like _Minecraft_ and _No Man's Sky_.

#cite(<pseudo_cities>) demonstrates how "pseudo-infinite" cities could be generated in real time by using pseudo-random seeds and caching techniques to maintain variety and performance on weak hardware. Their floor mapping algorithm for constructing the buildings is based on simple shapes overlapping on each other with different height, which results in realistic looking pseudo buildings. 

#cite(<procedural_and_manual>) further delves into this topic by approaching to find a middle ground of the two common approaches, procedural generation and manual edititing, aiming to combine the efficiency and expansiveness of algorithms and techniques with the creativity and variety of human design. In contrast to these researches, that highlight the challenges of balancing automation and its strong points of efficiency and scalability with manual design, this work explores the idea of integrating LLMs in the process of procedurally generating game environments to reduce the intervention of humans and directly produced full fledged, sementically rich and unique game worlds.

== Generative AI for Interactive Environments

Recent advances in generative AI approach a whole new perspective of what can be procedurally generated. #cite(<genie_env>) introduces a generative AI model that is capable of transforming text, images even sketches into playable small scaled game environments. Although it is mentioned that the resulting small scaled game environments provide bad performance in form of low frames per second, it still is impressive ground work for future researches. 

Similarly shows the work #cite(<generative_agents>) how trained computational software, better known as generative agents, simulate believable human behaviour with everday tasks, their own memory, planning and other mechanisms to consistantly act as humans over time. Importantly to mention, does this paper discuss the ethics of such technology, that it can be used for parasocial relationships, deepfakes, manipulative uses and suggests safeguards, such as fine tuning the training to act less as close friends, but more as simulated characters.

#pagebreak()

== Continual Discovery in Dynamic Worlds

#cite(<voyager>) presented _Voyager_ an LLM-powered lifelong learning agent for Minecraft, which is capable of autonomously learning skills, storing them in memory and using them in new contexts. _Voyager_ demonstrates how LLMs can be used as a main source point of powering agents and other processes, which is similar to the goals of this thesis, yet does this work follow a different scope. _Voyager_ focuses on traing an agent to aquire skills, but this work focuses on environmental generation, how the world itself can be generated and adapted automatically through LLM integration.

== Scoping Reviews and Field Overviews
<sec:scopingreview>

#cite(<scoping_review>) conducted a comprehensive scoping review of 76 publications on LLMs in video games, identifying four major points: game AI and agents, development, narrative, and research. The review highlights the rapid growth of research area on LLMs integration into game development and the many different directions and approaches it can have, while it still shows that its integration into adaptive world generation remains unexplored. This thesis contributes to filling this gap by developing a prototype system for a LLM-based world generation system based on semantic relations.

== Differentiating Factors of This Thesis

Compared to existing literature, this work differentiates in three main aspects:

+ *Focus on adaptivity*: While other work often pre-generates environments or agents, this prototype explores the idea of adaptively generating worlds, depending on minimal prior user input.

+ *Focus on Game Environment*: As mentioned in @sec:scopingreview does this thesis focus on the adaptive generaion of a game environment, rather then training agents, enhancing narratives and other researches focused on the story aspect of games.

+ *Practical Prototype Implementation*: By developing a prototype with LLM integration in its process of generating meta-data and prompts for a game world and using it in a modular game engine, the prototype shows technical feasibility, performance constraints and user testing - aspects less examined in earlier conceptual researches.
