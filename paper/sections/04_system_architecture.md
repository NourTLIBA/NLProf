# System architecture

_Draft, 31 December 2026._

NLProf is built as a set of small services that communicate only through a shared HTTP contract. This choice follows from the research question. To compare a retrieval-augmented tutor (Approach A) with a task-routed mixture of experts (Approach B), everything around the two approaches has to be identical: the interface the student uses, the grader, and the evaluation harness.

## Components

| Service | Role | Endpoints |
|---|---|---|
| Tutor, Approach A (`rag`) | Retrieves course passages and answers with citations | `/v1/chat`, `/v1/retrieve` |
| Tutor, Approach B (`moe`) | Routes the request to a task expert | `/v1/chat`, `/v1/exercises` |
| Grader (`grader`) | Marks theory and code answers, checks plagiarism, verifies generated content | `/v1/grade`, `/v1/verify`, `/v1/stats` |
| Front-end | Chat, exercises and instructor dashboard | calls the services above |

```
              Front-end (chat, exercises, dashboard)
                 |                             |
        /v1/chat, /v1/exercises        /v1/grade, /v1/stats
                 |                             |
     +-----------+-----------+                 |
     |                       |                 |
 Approach A: RAG      Approach B: MoE       Grader
 retrieval + LLM      router + experts      sandbox, rubric judge,
                                            plagiarism, verification
     ^                       ^                 ^
     +---------- evaluation harness -----------+
```

## A contract shared by both approaches

The interface is specified in OpenAPI, with JSON Schemas for the three data objects that services exchange: course chunks, question items and marking grids. A chat request contains the message, the conversation history, an optional task and the student's level. A chat response contains the answer in Markdown with LaTeX, the sources, the task, the name of the expert that answered and the latency. Approach A and Approach B return the same object, so changing approach means changing one address.

The contract is also a testing tool. A mock service returns valid canned data for every endpoint, which allowed each part to be developed before the others existed. Shared validators check a service's responses against the specification in its unit tests, and a smoke test does the same against the running services.

## Path of a request

**Approach A.** The service searches the indexed course chunks, passes the five best passages to the language model, and asks for an answer that cites them. If the answer cites no passage, it is still shown, with a note that no course passage supports it. When the search returns nothing, or the answer cites a passage that was not retrieved, the service says that it did not find enough evidence. When there is a conversation history, the student's previous message is added to the search query so that follow-up questions work.

**Approach B.** The router embeds the message and a logistic regression assigns one of five tasks: summarise, explain, exercise, feedback or general. The first four tasks each have an expert, meant to be a LoRA adapter on the shared base model. In the final setup only the summariser and the exercise writer use their adapter. Explanations and feedback use the base model with the prompt of the task, because their trained adapters gave wrong results. General requests also go to the base model. If the interface already knows the task, for example on the exercise page, it sends it and the router is skipped. The response names the expert, and says so when an expert is only the base model with a task prompt.

Both approaches use the same base model, Qwen3-4B-Instruct-2507, so that differences in the results come from the approach and not from the model.

**Grading.** A multiple choice answer is compared with the key. Other answers are marked criterion by criterion against a marking grid. The website keeps the marks it receives and computes the instructor's statistics from them. Student code runs in a single-use Docker container without network access, with a read-only file system and limits on memory, processor use, number of processes and time. Theory answers are marked by a language model that receives the grid. The grader also compares submissions with each other to detect copying.

## Separation of training and test data

The question set is divided into training, development and test parts, and the test part is frozen with a hash. The program that builds the expert training sets reads this division and rejects every test question, every question set aside, and any question missing from the division. Development questions are written to separate files and used only to follow the validation loss. An automated test covers these rules.

## Deployment

Each service has its own container, and Docker Compose starts them on fixed ports, either with mock services or with the real ones. Continuous integration runs the style checks and tests, then starts the containers and calls every endpoint.
