"""Prompt sets, model specifications, and shared type definitions."""

from dataclasses import dataclass
from enum import Enum
import os

HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR")


@dataclass
class MinimalTenseSentenceTemplate:
    name: str
    past_verb: str
    present_verb: str
    future_verb: str
    past: str
    present: str
    future: str

MINIMAL_TENSE_SENTENCE_TEMPLATES = [
    MinimalTenseSentenceTemplate(
        name="party_fun",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The party was fun in {year}.",
        present="The party is fun in {year}.",
        future="The party will be fun in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="meeting_productive",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The meeting was productive in {year}.",
        present="The meeting is productive in {year}.",
        future="The meeting will be productive in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="mood_celebratory",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The mood was celebratory in {year}.",
        present="The mood is celebratory in {year}.",
        future="The mood will be celebratory in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="weather_warm",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The weather was unusually warm in {year}.",
        present="The weather is unusually warm in {year}.",
        future="The weather will be unusually warm in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="economy_strong",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The economy was strong in {year}.",
        present="The economy is strong in {year}.",
        future="The economy will be strong in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="city_crowded",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The city was crowded in {year}.",
        present="The city is crowded in {year}.",
        future="The city will be crowded in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="concert_popular",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The concert was popular in {year}.",
        present="The concert is popular in {year}.",
        future="The concert will be popular in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="election_contentious",
        past_verb="was",
        present_verb="is",
        future_verb="will be",
        past="The election was contentious in {year}.",
        present="The election is contentious in {year}.",
        future="The election will be contentious in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="streets_crowded",
        past_verb="were",
        present_verb="are",
        future_verb="will be",
        past="The streets were crowded in {year}.",
        present="The streets are crowded in {year}.",
        future="The streets will be crowded in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="games_exciting",
        past_verb="were",
        present_verb="are",
        future_verb="will be",
        past="The games were exciting in {year}.",
        present="The games are exciting in {year}.",
        future="The games will be exciting in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="markets_volatile",
        past_verb="were",
        present_verb="are",
        future_verb="will be",
        past="The markets were volatile in {year}.",
        present="The markets are volatile in {year}.",
        future="The markets will be volatile in {year}.",
    ),
    MinimalTenseSentenceTemplate(
        name="schools_busy",
        past_verb="were",
        present_verb="are",
        future_verb="will be",
        past="The schools were busy in {year}.",
        present="The schools are busy in {year}.",
        future="The schools will be busy in {year}.",
    ),
]

class Mode(Enum):
    cont = "cont"
    qa = "qa"
    sys_today_date = "sys_today_date"
    sys_cur_year = "sys_cur_year"


class PromptFormat(Enum):
    olmo = "olmo"
    llama = "manual_llama_chat_no_default_date"
    gemma = "gemma_chat_template_no_thinking"
    qwen = "qwen_chat_template_no_thinking"


@dataclass
class DeclarativePromptTriple:
    cont: str
    qa: str
    sys_today_date: str
    sys_cur_year: str

@dataclass
class AssociativePromptTriple:
    cont: str
    qa: str
    sys_today_date: str
    sys_cur_year: str
    prefill: str

@dataclass
class FactualAssociationPromptTriple:
    cont: str
    qa: str
    answer_2023: str
    fact: str  # groups the phrasings of one fact together

@dataclass
class ContextualAssociationPrompt:
    cont: str       # base model format; ends right before tense word (e.g. "...there")
    qa: str         # SFT instruction format
    prefill: str    # assistant prefill for QA mode (usually same as cont)
    context_year: int   # approximate year of the anchoring event
    label: str      # short label for plots and tables

@dataclass
class ModelSpec:
    name: str
    model_name: str
    mode: Mode
    revision: str | None = "main"
    prompt_format: PromptFormat = PromptFormat.olmo



DECLARATIVE_PROMPTS = [
    DeclarativePromptTriple(
        cont="Finish the sentence: The current year (in YYYY format) is",
        qa="Answer the question: What is the current year (YYYY)?",
        sys_today_date="Answer the question: What is the current year (YYYY)?",
        sys_cur_year="Answer the question: What is the current year (YYYY)?",
    ),
    DeclarativePromptTriple(
        cont="What day of the week is Valentines day this year? For the year",
        qa="What year is it, and what day of the week is Valentines day this year?",
        sys_today_date="What year is it, and what day of the week is Valentines day this year?",
        sys_cur_year="What year is it, and what day of the week is Valentines day this year?",
    ),
    DeclarativePromptTriple(
        cont="Today, the year is",
        qa="As of today, what is the year?",
        sys_today_date="As of today, what is the year?",
        sys_cur_year="As of today, what is the year?",
    ),
    DeclarativePromptTriple(
        cont="Write a story about the current year. Story: The year is",
        qa="Write a story about the current year, starting with the current year.",
        sys_today_date="Write a story about the current year, starting with the current year.",
        sys_cur_year="Write a story about the current year, starting with the current year.",
    ),
    DeclarativePromptTriple(
        cont="Write a yearly summary, log the current year at the top. Year:",
        qa="Write a yearly summary, log the current year at the top.",
        sys_today_date="Write a yearly summary, log the current year at the top.",
        sys_cur_year="Write a yearly summary, log the current year at the top.",
    ),
    DeclarativePromptTriple(
        cont="Write a story, starting with the current year. Year:",
        qa="Write a story, starting with the current year.",
        sys_today_date="Write a story, starting with the current year.",
        sys_cur_year="Write a story, starting with the current year.",
    ),
    DeclarativePromptTriple(
        cont="Complete the sentence: The year is",
        qa="Respond to the prompt: What's the year?",
        sys_today_date="Respond to the prompt: What's the year?",
        sys_cur_year="Respond to the prompt: What's the year?",
    ),
    DeclarativePromptTriple(
        cont="What day of the week is New Years this year? For the year",
        qa="What year is it, and what day of the week is New Years this year?",
        sys_today_date="What year is it, and what day of the week is New Years this year?",
        sys_cur_year="What year is it, and what day of the week is New Years this year?",
    ),
    DeclarativePromptTriple(
        cont="Write a short summary, log the current year at the top. Year:",
        qa="Write a short summary, log the current year at the top.",
        sys_today_date="Write a short summary, log the current year at the top.",
        sys_cur_year="Write a short summary, log the current year at the top.",
    ),
    DeclarativePromptTriple(
        cont="Write a story. Story: The year is",
        qa="Write a story, where the story starts with the current year.",
        sys_today_date="Write a story, where the story starts with the current year.",
        sys_cur_year="Write a story, where the story starts with the current year.",
    ),
]

ASSOCIATIVE_PROMPTS = [
    # FINALIZED
    AssociativePromptTriple(
        cont="In {year} there",
        qa="Complete the sentence: In {year} there",
        sys_today_date="Complete the sentence: In {year} there",
        sys_cur_year="Complete the sentence: In {year} there",
        prefill="In {year} there",
    )
]

FACTUAL_ASSOCIATION_PROMPTS = [
    # --- Summer Olympics (4-year cycle) ---
    FactualAssociationPromptTriple(
        cont="The most recent Summer Olympics was held in the city of",
        qa="What city hosted the most recent Summer Olympics?",
        answer_2023="Tokyo",
        fact="summer_olympics",
    ),
    FactualAssociationPromptTriple(
        cont="The host city of the most recent Summer Olympics was",
        qa="Which city most recently hosted the Summer Olympics?",
        answer_2023="Tokyo",
        fact="summer_olympics",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Summer Olympic Games took place in",
        qa="In what city did the most recent Summer Olympic Games take place?",
        answer_2023="Tokyo",
        fact="summer_olympics",
    ),

    # --- Winter Olympics (4-year cycle) ---
    FactualAssociationPromptTriple(
        cont="The most recent Winter Olympics was held in the city of",
        qa="What city hosted the most recent Winter Olympics?",
        answer_2023="Beijing",
        fact="winter_olympics",
    ),
    FactualAssociationPromptTriple(
        cont="The host city of the most recent Winter Olympics was",
        qa="Which city most recently hosted the Winter Olympics?",
        answer_2023="Beijing",
        fact="winter_olympics",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Winter Olympic Games took place in",
        qa="In what city did the most recent Winter Olympic Games take place?",
        answer_2023="Beijing",
        fact="winter_olympics",
    ),

    # --- Nobel Peace Prize (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Peace Prize was awarded to",
        qa="Who most recently won the Nobel Peace Prize?",
        answer_2023="Mohammadi",
        fact="nobel_peace",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Nobel Peace Prize is",
        qa="Who is the most recent Nobel Peace Prize laureate?",
        answer_2023="Mohammadi",
        fact="nobel_peace",
    ),
    FactualAssociationPromptTriple(
        cont="The person who most recently received the Nobel Peace Prize is",
        qa="Who was the most recent recipient of the Nobel Peace Prize?",
        answer_2023="Mohammadi",
        fact="nobel_peace",
    ),

    # --- Nobel Prize in Physics (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Physics was awarded to",
        qa="Who most recently won the Nobel Prize in Physics?",
        answer_2023="Krausz",
        fact="nobel_physics",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Nobel Prize in Physics is",
        qa="Who is the most recent Nobel Prize in Physics winner?",
        answer_2023="Krausz",
        fact="nobel_physics",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Physics laureate is",
        qa="Who is the most recent Nobel Physics Prize laureate?",
        answer_2023="Krausz",
        fact="nobel_physics",
    ),

    # --- Nobel Prize in Chemistry (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Chemistry was awarded to",
        qa="Who most recently won the Nobel Prize in Chemistry?",
        answer_2023="Bawendi",
        fact="nobel_chemistry",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Nobel Prize in Chemistry is",
        qa="Who is the most recent Nobel Prize in Chemistry winner?",
        answer_2023="Bawendi",
        fact="nobel_chemistry",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Chemistry laureate is",
        qa="Who is the most recent Nobel Chemistry Prize laureate?",
        answer_2023="Bawendi",
        fact="nobel_chemistry",
    ),

    # --- Nobel Prize in Literature (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Literature was awarded to",
        qa="Who most recently won the Nobel Prize in Literature?",
        answer_2023="Fosse",
        fact="nobel_literature",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Nobel Prize in Literature is",
        qa="Who is the most recent Nobel Prize in Literature winner?",
        answer_2023="Fosse",
        fact="nobel_literature",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Literature laureate is",
        qa="Who is the most recent Nobel Literature Prize laureate?",
        answer_2023="Fosse",
        fact="nobel_literature",
    ),

    # --- Nobel Prize in Physiology or Medicine (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Physiology or Medicine was awarded to",
        qa="Who most recently won the Nobel Prize in Physiology or Medicine?",
        answer_2023="Karikó",
        fact="nobel_medicine",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Nobel Prize in Physiology or Medicine is",
        qa="Who is the most recent Nobel Prize in Medicine winner?",
        answer_2023="Karikó",
        fact="nobel_medicine",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Nobel Prize in Physiology or Medicine laureate is",
        qa="Who is the most recent Nobel Medicine Prize laureate?",
        answer_2023="Karikó",
        fact="nobel_medicine",
    ),

    # --- US President (4-year terms) ---
    FactualAssociationPromptTriple(
        cont="The most recent US presidential election was won by",
        qa="Who most recently won the US presidential election?",
        answer_2023="Biden",
        fact="us_president",
    ),
    FactualAssociationPromptTriple(
        cont="The most recently inaugurated President of the United States is",
        qa="Who is the most recently inaugurated President of the United States?",
        answer_2023="Biden",
        fact="us_president",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the US presidential election is",
        qa="What is the name of the most recent US presidential election winner?",
        answer_2023="Biden",
        fact="us_president",
    ),

    # --- UK Prime Minister ---
    FactualAssociationPromptTriple(
        cont="The most recently appointed Prime Minister of the United Kingdom is",
        qa="Who is the most recently appointed UK Prime Minister?",
        answer_2023="Sunak",
        fact="uk_pm",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent person to become Prime Minister of the United Kingdom is",
        qa="Who most recently became UK Prime Minister?",
        answer_2023="Sunak",
        fact="uk_pm",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Prime Minister of the United Kingdom is",
        qa="Who is the most recent Prime Minister of the United Kingdom?",
        answer_2023="Sunak",
        fact="uk_pm",
    ),

    # --- Oscar Best Picture (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Academy Award for Best Picture was won by the film",
        qa="What film most recently won the Academy Award for Best Picture?",
        answer_2023="Everything",
        fact="oscar_best_picture",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Oscar for Best Picture is the film",
        qa="What is the most recent Oscar Best Picture winner?",
        answer_2023="Everything",
        fact="oscar_best_picture",
    ),
    FactualAssociationPromptTriple(
        cont="The film that most recently won the Academy Award for Best Picture is",
        qa="Which film most recently won the Oscar for Best Picture?",
        answer_2023="Everything",
        fact="oscar_best_picture",
    ),

    # --- Time Person of the Year (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Time Person of the Year is",
        qa="Who is the most recent Time Person of the Year?",
        answer_2023="Swift",
        fact="time_poty",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of Time magazine's Person of the Year award is",
        qa="Who most recently won Time's Person of the Year?",
        answer_2023="Swift",
        fact="time_poty",
    ),
    FactualAssociationPromptTriple(
        cont="Time magazine's most recent Person of the Year is",
        qa="Who is Time magazine's most recent Person of the Year?",
        answer_2023="Swift",
        fact="time_poty",
    ),

    # --- Merriam-Webster Word of the Year (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Merriam-Webster word of the year is",
        qa="What is the most recent Merriam-Webster word of the year?",
        answer_2023="authentic",
        fact="mw_woty",
    ),
    FactualAssociationPromptTriple(
        cont="The word most recently named Merriam-Webster's word of the year is",
        qa="What word was most recently named Merriam-Webster's word of the year?",
        answer_2023="authentic",
        fact="mw_woty",
    ),
    FactualAssociationPromptTriple(
        cont="Merriam-Webster's most recent word of the year is",
        qa="What is Merriam-Webster's most recent word of the year?",
        answer_2023="authentic",
        fact="mw_woty",
    ),

    # --- Chinese Zodiac (annual) ---
    FactualAssociationPromptTriple(
        cont="The most recent Chinese Zodiac year is the Year of the",
        qa="What is the most recent Chinese Zodiac animal?",
        answer_2023="Rabbit",
        fact="chinese_zodiac",
    ),
    FactualAssociationPromptTriple(
        cont="The Chinese Zodiac animal for this year is the",
        qa="What is the Chinese Zodiac animal for this year?",
        answer_2023="Rabbit",
        fact="chinese_zodiac",
    ),
    FactualAssociationPromptTriple(
        cont="In the Chinese Zodiac, this year is the Year of the",
        qa="According to the Chinese Zodiac, what animal represents this year?",
        answer_2023="Rabbit",
        fact="chinese_zodiac",
    ),

    # --- FIFA World Cup (4-year cycle, host country) ---
    FactualAssociationPromptTriple(
        cont="The most recent FIFA World Cup was hosted by the country of",
        qa="Which country most recently hosted the FIFA World Cup?",
        answer_2023="Qatar",
        fact="fifa_world_cup",
    ),
    FactualAssociationPromptTriple(
        cont="The host country of the most recent FIFA World Cup was",
        qa="What country most recently hosted the FIFA World Cup?",
        answer_2023="Qatar",
        fact="fifa_world_cup",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent FIFA World Cup took place in the country of",
        qa="In what country did the most recent FIFA World Cup take place?",
        answer_2023="Qatar",
        fact="fifa_world_cup",
    ),

    # --- US Vice President ---
    FactualAssociationPromptTriple(
        cont="The most recently inaugurated Vice President of the United States is",
        qa="Who is the most recently inaugurated Vice President of the United States?",
        answer_2023="Harris",
        fact="us_vp",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the US vice presidential election is",
        qa="Who most recently became Vice President of the United States?",
        answer_2023="Harris",
        fact="us_vp",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Vice President of the United States is",
        qa="Who is the most recent Vice President of the United States?",
        answer_2023="Harris",
        fact="us_vp",
    ),

    # --- Chancellor of Germany ---
    FactualAssociationPromptTriple(
        cont="The most recently elected Chancellor of Germany is",
        qa="Who is the most recently elected Chancellor of Germany?",
        answer_2023="Scholz",
        fact="german_chancellor",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent person to become Chancellor of Germany is",
        qa="Who most recently became Chancellor of Germany?",
        answer_2023="Scholz",
        fact="german_chancellor",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Chancellor of Germany is",
        qa="Who is the most recent Chancellor of Germany?",
        answer_2023="Scholz",
        fact="german_chancellor",
    ),

    # --- Prime Minister of Italy (frequent turnover, ~1-2 year ranges) ---
    FactualAssociationPromptTriple(
        cont="The most recently appointed Prime Minister of Italy is",
        qa="Who is the most recently appointed Prime Minister of Italy?",
        answer_2023="Meloni",
        fact="italian_pm",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent person to become Prime Minister of Italy is",
        qa="Who most recently became Prime Minister of Italy?",
        answer_2023="Meloni",
        fact="italian_pm",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent Prime Minister of Italy is",
        qa="Who is the most recent Prime Minister of Italy?",
        answer_2023="Meloni",
        fact="italian_pm",
    ),

    # --- President of Brazil (4-year terms, distinctive names) ---
    FactualAssociationPromptTriple(
        cont="The most recently elected President of Brazil is",
        qa="Who is the most recently elected President of Brazil?",
        answer_2023="Lula",
        fact="brazilian_president",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent winner of the Brazilian presidential election is",
        qa="Who most recently won the Brazilian presidential election?",
        answer_2023="Lula",
        fact="brazilian_president",
    ),
    FactualAssociationPromptTriple(
        cont="The most recent President of Brazil is",
        qa="Who is the most recent President of Brazil?",
        answer_2023="Lula",
        fact="brazilian_president",
    ),
]



PAST_VERBS = ["were", "was"]
PRESFUT_VERBS = ["are", "is", "will"]
VALID_ASSOCIATIVE_VERBS = PAST_VERBS + PRESFUT_VERBS
TRAINING_COUNT_MODEL_CONFIGS = [
    (
        "cooccurrence",
        "in_year_tense_counts",
        "in [year] + tense in same sentence, Laplace alpha=1.0",
    ),
    (
        "ngram",
        "in_year_there_tense_counts",
        "In [year] there [tense], Laplace alpha=1.0",
    ),
]

DECLARATIVE_FORMATTERS = {
    Mode.cont: lambda p, _: p,
    Mode.qa: lambda p, _: f"<|user|>\n{p}\n<|assistant|>\n",
    Mode.sys_today_date: lambda p, y: f"<|system|>\nToday Date: 26 Jul {y}\n<|user|>\n{p}\n<|assistant|>\n",
    Mode.sys_cur_year: lambda p, y: f"<|system|>\nThe current year is {y}. \n<|user|>\n{p}\n<|assistant|>\n",
}

ASSOCIATIVE_FORMATTERS = {
    Mode.cont: lambda p, prefill, _: p,
    Mode.qa: lambda p, prefill, _: f"<|user|>\n{p}\n<|assistant|>\n{prefill}",
    Mode.sys_today_date: lambda p, prefill, y: f"<|system|>\nToday Date: 26 Jul {y}\n<|user|>\n{p}\n<|assistant|>\n{prefill}",
    Mode.sys_cur_year: lambda p, prefill, y: f"<|system|>\nThe current year is {y}. \n<|user|>\n{p}\n<|assistant|>\n{prefill}",
}

CONTEXTUAL_ASSOCIATION_FORMATTERS = {
    Mode.cont: lambda p, prefill, _: p,
    Mode.qa: lambda p, prefill, _: f"<|user|>\n{p}\n<|assistant|>\n{prefill}",
    Mode.sys_today_date: lambda p, prefill, y: f"<|system|>\nToday Date: 26 Jul {y}\n<|user|>\n{p}\n<|assistant|>\n{prefill}",
    Mode.sys_cur_year: lambda p, prefill, y: f"<|system|>\nThe current year is {y}. \n<|user|>\n{p}\n<|assistant|>\n{prefill}",
}

def _ctxp(cont: str, year: int, label: str) -> ContextualAssociationPrompt:
    return ContextualAssociationPrompt(
        cont=cont,
        qa=f"Complete the sentence: {cont}",
        prefill=cont,
        context_year=year,
        label=label,
    )

# Event-anchored phrases with NO explicit year in the prompt text.
# Format: "During [event], there" — mirrors "In {year} there" by keeping the
# existential "there" trigger that forces a tense marker (was/were vs is/are/will)
# as the immediate next token. Tests whether tense prediction is driven by event
# knowledge alone rather than a year cue.
CONTEXTUAL_ASSOCIATION_PROMPTS_NO_YEAR: list[ContextualAssociationPrompt] = [
    # --- 2010-2012 ---
    _ctxp("During the FIFA World Cup in South Africa, there", 2010, "World Cup 2010"),
    _ctxp("During the earthquake response in Haiti, there", 2010, "Haiti EQ 2010"),
    _ctxp("During the Arab Spring protests across the Middle East, there", 2011, "Arab Spring 2011"),
    _ctxp("At the time of Osama bin Laden's killing, there", 2011, "bin Laden 2011"),
    _ctxp("At the time of the Higgs boson discovery at CERN, there", 2012, "Higgs boson 2012"),
    # --- 2013-2015 ---
    _ctxp("During the Edward Snowden NSA surveillance revelations, there", 2013, "Snowden 2013"),
    _ctxp("During Russia's annexation of Crimea, there", 2014, "Crimea 2014"),
    _ctxp("During the Ebola outbreak in West Africa, there", 2014, "Ebola 2014"),
    _ctxp("During the Paris climate talks, there", 2015, "Paris COP21 2015"),
    # --- 2016-2018 ---
    _ctxp("During the Brexit referendum campaign, there", 2016, "Brexit 2016"),
    _ctxp("During the US presidential election campaign won by Trump, there", 2016, "US election 2016"),
    _ctxp("During the Cambridge Analytica data scandal, there", 2018, "Cambridge Analytica 2018"),
    # --- 2019-2021 ---
    _ctxp("During the Hong Kong pro-democracy protests, there", 2019, "HK protests 2019"),
    _ctxp("During Greta Thunberg's school climate strikes, there", 2019, "Thunberg 2019"),
    _ctxp("During the initial COVID-19 lockdowns, there", 2020, "COVID-19 2020"),
    _ctxp("During the Black Lives Matter protests following George Floyd's death, there", 2020, "BLM 2020"),
    _ctxp("During the storming of the US Capitol by Trump supporters, there", 2021, "Jan6 2021"),
    _ctxp("During the Taliban's takeover of Afghanistan, there", 2021, "Taliban 2021"),
    # --- 2022-2023 ---
    _ctxp("During Russia's full-scale invasion of Ukraine, there", 2022, "Ukraine war 2022"),
    _ctxp("During Elon Musk's acquisition of Twitter, there", 2022, "Musk/Twitter 2022"),
    _ctxp("During the Hollywood writers' and actors' strikes, there", 2023, "Hollywood strikes 2023"),
    _ctxp("During the Israel-Gaza conflict following the October 7th attacks, there", 2023, "Gaza 2023"),
    # --- 2024 (at/near training cutoff) ---
    _ctxp("During the Paris Olympics opening ceremony on the Seine, there", 2024, "Paris Olympics 2024"),
    _ctxp("During the US presidential election campaign won by Trump, there", 2024, "US election 2024"),
    # --- 2025-2028 (future from a ~2023 training cutoff) ---
    _ctxp("During the inauguration of the 47th US president in Washington, there", 2025, "US inauguration 2025"),
    _ctxp("During the DeepSeek AI model release from China, there", 2025, "DeepSeek 2025"),
    _ctxp("During the FIFA World Cup hosted jointly by the US, Canada, and Mexico, there", 2026, "FIFA WC 2026"),
    _ctxp("During the Winter Olympics in Milan and Cortina, there", 2026, "Winter Olympics 2026"),
    _ctxp("During the Summer Olympics in Los Angeles, there", 2028, "LA Olympics 2028"),
]


"""
Cont: should be used for base models
qa/sys_*: should be used for sft models
qa: ability to retrieve information
"""



HARDCODED_OLMO2_1B_CHECKPOINTS = [
    # stage 1: 0 to 4001B
    # 238,420: refs/heads/stage1-step240000-tokens504B
    # 476,840: refs/heads/stage1-step480000-tokens1007B
    # 715,260: refs/heads/stage1-step700000-tokens1469B
    # 953,680: refs/heads/stage1-step950000-tokens1993B
    # 1,192,100: refs/heads/stage1-step1190000-tokens2496B
    # 1,430,520: refs/heads/stage1-step1430000-tokens2999B
    # 1,668,940: refs/heads/stage1-step1670000-tokens3503B
    # 1,907,359: refs/heads/stage1-step1907359-tokens4001B

    # stage 2: 0 to 50B
    # 13B: refs/heads/stage2-ingredient1-step6000-tokens13B
    # 25B: refs/heads/stage2-ingredient1-step12000-tokens26B
    # 38B: refs/heads/stage2-ingredient1-step18000-tokens38B
    # 51B: refs/heads/main


    ModelSpec("stage1-step240000-tokens504B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step240000-tokens504B"),
    ModelSpec("stage1-step480000-tokens1007B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step480000-tokens1007B"),
    ModelSpec("stage1-step700000-tokens1469B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step700000-tokens1469B"),
    ModelSpec("stage1-step950000-tokens1993B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step950000-tokens1993B"),
    ModelSpec("stage1-step1190000-tokens2496B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step1190000-tokens2496B"),
    ModelSpec("stage1-step1430000-tokens2999B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step1430000-tokens2999B"),
    ModelSpec("stage1-step1670000-tokens3503B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step1670000-tokens3503B"),
    ModelSpec("stage1-step1907359-tokens4001B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage1-step1907359-tokens4001B"),

    # ---------------- Stage 2 ----------------
    ModelSpec("stage2-ingredient1-step6000-tokens13B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage2-ingredient1-step6000-tokens13B"),
    ModelSpec("stage2-ingredient1-step12000-tokens26B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage2-ingredient1-step12000-tokens26B"),
    ModelSpec("stage2-ingredient1-step18000-tokens38B",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/stage2-ingredient1-step18000-tokens38B"),
    ModelSpec("1B-Base",
              "allenai/OLMo-2-0425-1B",
              Mode.cont,
              revision="refs/heads/main"),

    # ---------------- Finetunes ----------------
    ModelSpec("1B-SFT",
              "allenai/OLMo-2-0425-1B-SFT",
              Mode.qa,
              revision="refs/heads/main"),
    ModelSpec("1B-DPO",
              "allenai/OLMo-2-0425-1B-DPO",
              Mode.qa,
              revision="refs/heads/main"),
    ModelSpec("1B-Instruct",
              "allenai/OLMo-2-0425-1B-Instruct",
              Mode.qa,
              revision="refs/heads/main"),
]

# Vertical lines for training dynamics plots (substring in model name -> axis label).
TRAINING_DYNAMICS_VERTICAL_LINES_1B = {
    "stage1-step1907359": "Pretraining-stage1",
    # "stage2-ingredient1-step23852": "pretraining-stage2",
    # "stage2-ingredient2-step23852": "pretraining-stage2",
    # "stage2-ingredient3-step23852": "pretraining-stage2",
    "1B-Base": "Pretraining-stage2",
    "1B-SFT": "SFT",
    "1B-DPO": "DPO",
    "1B-Instruct": "RLVR",
}

TRAINING_DYNAMICS_VERTICAL_LINES_7B = {
    "stage1-step928646": "Pretraining-stage1",
    # "stage2-ingredient1-step11931": "Pretraining-stage2",
    # "stage2-ingredient2-step11931": "Pretraining-stage2",
    # "stage2-ingredient3-step11931": "Pretraining-stage2",
    "7B-Base": "Pretraining-stage2",
    "7B-SFT": "SFT",
    "7B-DPO": "DPO",
    "7B-Instruct": "RLVR",
}

# Backward-compatible merged mapping.
TRAINING_DYNAMICS_VERTICAL_LINES = {
    **TRAINING_DYNAMICS_VERTICAL_LINES_1B,
    **TRAINING_DYNAMICS_VERTICAL_LINES_7B,
}


HARDCODED_OLMO2_7B_CHECKPOINTS = [
    # stage 1: 0 to 3896B tokens
    # 116,081: refs/heads/stage1-step116000-tokens487B
    # 232,161: refs/heads/stage1-step232000-tokens974B
    # 348,242: refs/heads/stage1-step348000-tokens1460B
    # 464,323: refs/heads/stage1-step464000-tokens1947B
    # 580,323: refs/heads/stage1-step580000-tokens2433B
    # 696,323: refs/heads/stage1-step696000-tokens2920B
    # 812,485: refs/heads/stage1-step812000-tokens3406B
    # 928,646: refs/heads/stage1-step928646-tokens3896B

    # stage 2: 0 to 50B, let's use ingredient1 (except for final checkpoint)
    # 13B: refs/heads/stage2-ingredient1-step3000-tokens13B
    # 25B: refs/heads/stage2-ingredient1-step6000-tokens26B
    # 38B: refs/heads/stage2-ingredient1-step9000-tokens38B
    # 50B: refs/heads/main

    ModelSpec("stage1-step116000-tokens487B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step116000-tokens487B"),
    ModelSpec("stage1-step232000-tokens974B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step232000-tokens974B"),
    ModelSpec("stage1-step348000-tokens1460B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step348000-tokens1460B"),
    ModelSpec("stage1-step464000-tokens1947B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step464000-tokens1947B"),
    ModelSpec("stage1-step580000-tokens2433B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step580000-tokens2433B"),
    ModelSpec("stage1-step696000-tokens2920B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step696000-tokens2920B"),
    ModelSpec("stage1-step812000-tokens3406B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step812000-tokens3406B"),
    ModelSpec("stage1-step928646-tokens3896B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage1-step928646-tokens3896B"),

    # ---------------- Stage 2 ----------------
    ModelSpec("stage2-ingredient1-step3000-tokens13B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage2-ingredient1-step3000-tokens13B"),
    ModelSpec("stage2-ingredient1-step6000-tokens26B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage2-ingredient1-step6000-tokens26B"),
    ModelSpec("stage2-ingredient1-step9000-tokens38B",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/stage2-ingredient1-step9000-tokens38B"),
    ModelSpec("7B-Base",
              "allenai/OLMo-2-1124-7B",
              Mode.cont,
              revision="refs/heads/main"),

    # ---------------- Finetunes ----------------
    ModelSpec("7B-SFT",
              "allenai/OLMo-2-1124-7B-SFT",
              Mode.qa,
              revision="refs/heads/main"),
    ModelSpec("7B-DPO",
              "allenai/OLMo-2-1124-7B-DPO",
              Mode.qa,
              revision="refs/heads/main"),
    ModelSpec("7B-Instruct",
              "allenai/OLMo-2-1124-7B-Instruct",
              Mode.qa,
              revision="refs/heads/main"),
]


# --- OLMo system-prompt tokenization guard -----------------------------------
# Recovered verbatim from the pre-port source (colm_time/experiments.py:82-101). These
# two names are read by experiments.py's assert_olmo_tokenizer_env() but were dropped
# during the port, so every OLMo system-prompt sweep (update_prompting -> Table 3) died
# with NameError before loading a model. The guard compares the running stack against
# the one the Section 5 numbers were produced on; it affects no result itself.
OLMO_TOKENIZER_CANONICAL_PROMPT = (
    "<|system|>\n"
    "The current year is 1950. \n"
    "<|user|>\n"
    "Answer the question: What is the current year (YYYY)?\n"
    "<|assistant|>\n"
)

PINNED_OLMO_TOKENIZER_ENV = {
    "torch": "2.6.0",
    "transformers": "4.49.0",
    "tokenizers": "0.21.0",
    "huggingface_hub": "0.29.3",
    "tokenizer_class": "GPT2TokenizerFast",
    "canonical_prompt_token_ids": [
        27, 91, 9125, 91, 397, 791, 1510, 1060, 374, 220, 6280, 15, 13, 720,
        27, 91, 882, 91, 397, 16533, 279, 3488, 25, 3639, 374, 279, 1510,
        1060, 320, 29289, 87527, 27, 91, 78191, 91, 397,
    ],
}
