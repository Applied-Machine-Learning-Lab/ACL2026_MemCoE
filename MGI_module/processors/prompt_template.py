"""统一的Prompt模板"""

# MCQ模板（PersonaMem, ImplicitPersona, PrefEval）
MCQ_TEMPLATE = """
You are presented with a question and its corresponding options. Find the most appropriate option to the question based on user preference in memory and give your final answer (a), (b), (c), or (d).  Put the answer in \\boxed{{}}.

<question> {question} </question> 

<options> {options} </options>

<memory> {memory} </memory>

Your answer:
"""

# 开放式问答模板（PersonaBench）
OPEN_QA_TEMPLATE = """
You are provided with the following relevant information about a user:

<memory> {memory} </memory>

Answer the question below as directly and concisely as possible, using only the name(s) of the relevant entity or entities. Avoid adding any extra words or explanations.

<question> {question} </question>

Your answer:
"""
