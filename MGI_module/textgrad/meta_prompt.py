
###########################
TEMPLATE_LOSS = """
Below are two examples of memory updates: one labeled as `correct_case` and the other as `wrong_case`. 
These examples illustrate the process of updating memory blocks based on a user's question using `template_evolve` 
by querying a Large Language Model. 

Your task is to apply contrastive learning principles to thoroughly compare the correct and incorrect samples. 
Analyze the reasons why the correct sample is successful and identify the factors contributing to the failure of the wrong sample. 
Critically evaluate the issues present in `template_evolve`, and propose how it can better capture user preferences. 
Provide actionable suggestions and feedback for optimizing the template.

<correct_sample>
{correct_sample}
</correct_sample>

<wrong_sample>
{wrong_sample}
</wrong_sample>

# Definitions:
# - `user_question_or_message`: Represents the question or message provided by the user.
# - `correct_answer`: Denotes the correct answer to the given question.
# - `model_response`: Indicates the model's response, derived by combining the `user_question_or_message` with the `memory_bank`.
# - `memory_bank`: Refers to a storage area that is updated during the memory refinement process.

# The template requiring further refinement and optimization is as follows:

<template_evolve>
{template_evolve}
</template_evolve>

# Please provide suggestions and feedback on how this template can be improved and optimized. 
# Do not directly update the template content; focus solely on providing recommendations.
"""

###########################
TEMPLATE_AGGR = """You are provided with multiple feedback responses from different analyses. Your task is to synthesize these into a single, coherent feedback summary. Ensure that the final feedback:
1. Captures the key insights from each response.
2. Resolves any conflicting points by identifying the most consistent and relevant information.
3. Provides a clear and concise summary that reflects the overall consensus of the feedback.

Feedback Responses:
{feedback_responses}

Final Feedback Summary:
"""

###########################
TEMPLATE_OPTIM = """
Please refine and optimize the following instruction template `template_evolve` based on the provided feedback. 

# CRITICAL RULES:
# 1. You MUST preserve the following placeholder tokens in the template:
#    For `template_evolve_new`: {memory}, {chunk}
#    These placeholders are REQUIRED and must appear exactly as shown (with curly braces) in your output.
#    If any of these placeholders are missing, the template will fail to work.
# 2. Do NOT add any new placeholders. Only use the placeholders listed above.
#    Output the optimized prompt text directly without introducing any additional placeholder tokens.

# Below is the template that needs to be revised and improved:

<template_evolve>
{template_evolve}
</template_evolve>

# Please comprehensively adhere to the feedback provided below to update the template:

<feedback>
{feedback}
</feedback>

# Place the optimized version of the template within the following tags:

<template_evolve_new>
</template_evolve_new>
"""


###########

TEMPLATE_EVOLVE = """You are given a question with options, some new memory, and previous user memory. Read the new section and update the user memory.

<memory> {memory} </memory>

<section> {chunk} </section>

Updated user memory:
"""

# MCQ模板（PersonaMem, ImplicitPersona, PrefEval）
TEMPLATE_FINAL = """
You are presented with a question and its corresponding options. Find the most appropriate option to the question based on user preference in memory and give your final answer (a), (b), (c), or (d).  Put the answer in \\boxed{{}}.

<question> {question} </question> 

<options> {options} </options>

<memory> {memory} </memory>

Your answer:
"""

