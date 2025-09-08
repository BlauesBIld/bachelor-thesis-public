= Exposé – Bachelor Thesis
\
**Title:**  
*Using LLMs for Real-Time Adaptive Environments in Video Games*


**Student:** Dejan Zeljko

**Student ID:** cc221003 

**Supervisor:** Victor Schetinger  

**Degree Program:** Computer Science

== 1. Topic Description

This bachelor thesis explores the use of Large Language Models (LLMs), such as OpenAI’s GPT-4, for the real-time generation and adaptation of game environments, events, and narratives in video games. Unlike traditional approaches where game content is handcrafted and predefined, this work investigates how LLMs can be employed to dynamically shape game worlds based on the player’s real-time actions and decisions.

The concept of *Procedural Content Generation (PCG)* is central to this research, but this thesis moves beyond static PCG by introducing **adaptive and context-aware generation**. It focuses on enabling LLMs to influence not only dialogue and narrative branching but also the layout of environments, the emergence of new quests, character behavior, and even core game logic. The game world should feel alive—responding to the player in coherent, creative, and sometimes unpredictable ways.

The thesis takes a platform-agnostic approach: the prototype game may be developed in Unity, Unreal Engine, Godot, or a custom engine—depending on the requirements for LLM integration and the available tools. This reflects current industry interest in AI-driven content pipelines that are portable and extensible.

== 2. Motivation

Scientific Motivation

Modern games increasingly rely on personalization and reactivity to captivate users. LLMs offer a breakthrough in this regard, enabling developers to offload parts of content creation to AI systems while maintaining player engagement through unique and unrepeatable experiences.

While existing research showcases impressive results in NPC dialogue and static level design, few implementations allow for true *in-game adaptation*—live content generation that reacts to evolving gameplay contexts. This thesis aims to fill this gap by developing and testing a prototype capable of live scenario evolution, evaluating its effect on player immersion and satisfaction.

Personal Motivation

As a game developer and computer science student passionate about innovation and design, I am deeply interested in how emerging AI technologies can influence the future of interactive media. This project merges my interests in narrative design, system programming, and artificial intelligence—while contributing to a growing body of work in adaptive game systems.

== 3. Research Questions

- How can LLMs be practically integrated into a game engine to generate unique, coherent, and meaningful content in real-time?
- What technical challenges arise when using LLMs for live content generation (e.g., latency, prompt engineering, contextual memory)?
- In what ways can LLMs enhance player immersion through dynamically evolving environments and narrative threads?
- How do LLM-generated environments compare to human-authored content in terms of creativity, engagement, and logical consistency?
- Do players perceive LLM-generated adaptations as responsive, meaningful, and replayable?

== 4. Research Strategy

Implementation Phases

1. **Prototype Game Development**
   - Build a minimal yet extensible game framework where player actions affect the world state.
   - Include areas for interaction such as exploration, dialogue with NPCs, and goal-driven quests.
   - Focus on modularity and data flow to allow external LLM prompts to control in-game behavior.

2. **LLM Integration**
   - Use APIs such as OpenAI’s GPT-4 or open-source alternatives (e.g., LLaMA or Mistral) for content generation.
   - Architect the system so the game sends structured prompts to the LLM and interprets the output as:
     - Environmental changes (e.g., new paths, biomes, hazards)
     - NPC dialogue and behavioral trees
     - Dynamic questlines or emergent challenges

3. **Interaction Design**
   - Create scenarios where players make meaningful decisions (narrative or spatial).
   - Ensure that LLM output has a direct and observable effect on the game world.

4. **Evaluation & Testing**
   - Conduct user studies where players interact with the prototype.
   - Collect both quantitative data (completion time, number of unique events) and qualitative feedback (interviews, surveys).
   - Benchmark LLM-generated sessions against static, pre-authored sessions.

5. **Analysis**
   - Measure key metrics: coherence, originality, adaptability, player enjoyment.
   - Perform a SWOT analysis to understand strengths, weaknesses, opportunities, and threats of this method in production pipelines.

== 5. Relevance to Degree Program

This topic directly ties into multiple core areas of the Computer Science and Game Development curriculum:

- *Engine-Based Cross Reality Development:* Game engine architecture, system design, and integration of external tools.
- *C\# Development:* Code implementation and modular architecture.
- *User Experience and Evaluation:* Design of user studies and interpretation of interaction data.
- *Game Design:* Adaptive systems, player feedback loops, and systemic narrative structures.
- *3D Modelling and Animation:* If time allows, procedural adaptation could extend to spatial design using parametric models.

== 7. Key Literature

- Mavalankar, A., et al. (2024). *Genie: Generative Interactive Environments*. [arXiv:2402.15391](https://doi.org/10.48550/arXiv.2402.15391)
- Park, J. S., et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior*. [arXiv:2304.03442](https://doi.org/10.48550/arXiv.2304.03442)
- Sweetser, P. (2024). *Large Language Models and Video Games: A Preliminary Scoping Review*. [arXiv:2403.02613](https://doi.org/10.48550/arXiv.2403.02613)
- Wang, G., et al. (2023). *Voyager: An Open-Ended Embodied Agent with Large Language Models*. [arXiv:2305.16291](https://doi.org/10.48550/arXiv.2305.16291)

== 8. Optional Tools and Resources

- **APIs:** OpenAI, Anthropic Claude, or open-source LLMs with server hosting.
- **Engines:** Unity (C\#), Unreal (Blueprints or C++), Godot (GDScript).
- **Frameworks:** Node.js or Python for middleware between LLM and game engine.
- **Evaluation Tools:** Google Forms, in-game logging, screen recording for analysis.

