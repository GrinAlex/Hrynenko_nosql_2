# Частина 1 — Підготовка даних і вибір інструментів

## 1.2. Вибір інструментів

1. Чим Pinecone відрізняється від Qdrant і Chroma за моделлю розгортання, ліцензією і продуктивністю? У якому сценарії ви б обрали кожен із них?

Модель розгортання:

- Pinecone - керований хмарний сервіс. Немає self‑hosted варіанту. Це означає простоту запуску, але й vendor lock‑in. Pinecone - ідеальний вибір для швидкого старту MVP або продакшн-систем, де швидкість запуску важливіша за повний контроль над залізом.
- Qdrant - self-hosted векторна база даних. Її можна розгортати локально або у кластері, плюс є Qdrant Cloud.
- Chroma - орієнтована на локальну розробку та прототипи. Підтримує embedded‑режим у Python, self‑hosted та хмарні варіанти, але не оптимізована для масивних кластерів.

Ліцензія:

- Pinecone - закритий SaaS, пропрієтарна ліцензія.
- Qdrant - open‑source (Apache 2.0), з комерційними опціями у Qdrant Cloud.
- Chroma - open‑source (MIT), орієнтована на спільноту та швидкі експерименти.

Продуктивність:

- Pinecone - оптимізований для масштабних продакшн‑систем (мільярди векторів). Має serverless‑архітектуру, гібридний пошук (dense + sparse).
- Qdrant - дуже висока продуктивність завдяки Rust і HNSW‑графу. Добре масштабується у кластері, підтримує гібридний пошук (BM25 + dense). Використовується у великих ентерпрайз‑сценаріях.
- Chroma - продуктивність достатня для десятків мільйонів векторів, але не для мільярдів. Основний фокус - простота інтеграції з Python та LLM‑фреймворками.

Сценарій вибору:

- Pinecone - якщо потрібна продакшн‑система на мільярди векторів, без бажання керувати інфраструктурою. Ідеально для enterprise RAG‑пайплайнів у хмарі.
- Qdrant - якщо важливі контроль, open‑source, продуктивність і гнучкість. Підходить для компаній з вимогами до data residency, регульованих галузей, або тих, хто хоче уникнути vendor lock‑in.
- Chroma - якщо мета - швидкий прототип, навчання, локальний RAG‑пайплайн. Найзручніший варіант для розробників, які експериментують з LLM і не потребують масштабування.

2. Чому для задачі пошуку по науковим текстам обрана модель specter2_base, а не універсальна all-MiniLM-L6-v2? Знайдіть картку моделі на HuggingFace і процитуйте, для яких задач вона навчена.

Модель specter2_base обрана для пошуку по наукових текстах, бо вона спеціально натренована на даних наукових статей і цитувань, тоді як all-MiniLM-L6-v2 є універсальною моделлю для загальних текстових ембедингів. Це дає значно кращу семантичну релевантність саме у науковому домені.

Цитата з [картки моделі Hugging Face](https://huggingface.co/allenai/specter2_base):

> SPECTER2 has been trained on over 6M triplets of scientific paper citations, which are available here. Post that it is trained with additionally attached task format specific adapter modules on all the SciRepEval training tasks.
>
> Task Formats trained on:
>
> - Classification
> - Regression
> - Proximity (Retrieval)
> - Adhoc Search
>   It builds on the work done in SciRepEval: A Multi-Format Benchmark for Scientific Document Representations and we evaluate the trained model on this benchmark as well.

3. Що написано у картці моделі про рекомендовану метрику схожості? Чому це важливо при створенні індексу?

Рекомендованою метрикою для порівняння ембедингів для specter2_base є cosine similarity. Це важливо, бо саме ця метрика забезпечує коректне порівняння семантичної близькості наукових текстів незалежно від довжини векторів. Це означає, що два тексти з подібним змістом, але різною нормою ембедингів, все одно будуть вважатися близькими. Для наукових статей це критично: довжина ембедингів може варіюватися залежно від стилю чи обсягу тексту, але семантична близькість визначається саме напрямком вектора. Якщо використати евклідову відстань, то довжина вектора може спотворювати результат, і релевантні документи будуть ранжуватися нижче.

## 1.3. Отримання ембеддингів

1. Поясніть, чому при використанні нормалізованих ембеддингів (одиничної довжини) косинусна схожість (cosine similarity) еквівалентна скалярному добутку (dot /product)?
   Косинусна схожість визначається як:

$\text{cosine}(u, v) = \frac{u \cdot v}{\|u\| \cdot \|v\|}$

де 𝑢 ⋅ 𝑣 - скалярний добуток, а ∥𝑢∥ та ∥𝑣∥ - довжини векторів.
Якщо ми нормалізуємо ембеддинги так, що ∥𝑢∥ = ∥𝑣∥ = 1, то знаменник стає рівним 1. У цьому випадку формула спрощується:

cosine (𝑢,𝑣) = 𝑢 ⋅ 𝑣

Тобто косинусна схожість і скалярний добуток дають однаковий результат.
Це важливо для індексації у векторних базах, бо дозволяє використовувати більш ефективні обчислення - замість нормалізації під час кожного запиту ми можемо працювати напряму зі скалярним добутком, що зменшує витрати часу та ресурсів.

# Частина 3 — Пошукові запити

Пошук з фільтрацією: порівняння видачі і пояснення відмінностей

- Запит: статті по reinforcement learning за останні 5 років і категорія cs.LG
  Не видав жодного результату, бо наші дані були часткові (лише 10_000) і так виявилося, що всі вони за 2007 рік.

- Запит: більш старі статті (до 2015 року), будь-яка категорія
  Одержали старі дані, що можуть бути не зовсім релевантними до запиту. Причиною цьому є те, що ми взяли частковий датасет у кількості 10_000 статей і всі вони за 2007 рік.

1. Чи збігаються топ-5 для cosine і dot product і чому?

Так, результати для cosine similarity та dot product збігаються. Це відбувається тому, що ми нормалізували ембеддинги до довжини 1 (normalize_embeddings=True). У такому випадку знаменник у формулі косинусної схожості ∥𝑢∥ ⋅ ∥𝑣∥ дорівнює 1, і вона спрощується до скалярного добутку:

cosine(𝑢, 𝑣) = 𝑢 ⋅ 𝑣
Тому обидві метрики дають однаковий порядок релевантності.

2. Чи відрізняються результати для L2 і чому?

ТОП‑5 для L2 distance збігся з cosine/dot product. Це пояснюється тим, що ембеддинги нормалізовані: для одиничних векторів мінімізація L2‑відстані еквівалентна максимізації косинусної схожості.
Якби ембеддинги не були нормалізовані, L2‑distance могла б давати інший порядок, бо вона враховує не лише напрямок, а й довжину вектора.

3. Що сталося б, якби ембеддинги не були нормалізовані?

- Cosine similarity - залишалася б коректною, бо вона завжди нормалізує довжини у знаменнику.
- Dot product - почав би залежати від довжини вектора: довші тексти чи документи отримували б штучно більші значення, навіть якщо їхній зміст не ближчий.
- L2 distance - теж спотворювала б результати, бо різна довжина векторів збільшувала б відстань, навіть якщо напрямки схожі.
  Саме тому ми провели нормалізацію ембедингів і тепер вона гарантує, що всі три метрики працюють узгоджено і відображають саме семантичну близькість, а не довжину тексту.

# Частина 4 — Chunking

1. Яка стратегія дає більш осмислені чанки?

Semantic chunking зазвичай дає більш осмислені результати, оскільки воно намагається зберегти цілі речення та логічні блоки тексту. Це означає, що кожен ембеддинг відображає завершену думку, а не випадковий набір слів. Fixed-size chunking нарізає текст механічно, за кількістю слів, і може розривати речення чи навіть абзаци посередині. У результаті семантика може втрачатися, а ембеддинг відображає лише частину контексту. Semantic chunking краще підходить для пошуку по довгих документах, де важливо зберегти зміст.

2. Чи є випадки розрізаних речень і як це впливає на ембеддинги?

Так, при fixed-size chunking речення часто розрізаються. Це створює ембеддинги, які містять уривок думки без завершення, що може знижувати якість пошуку. Модель отримує «шумний» контекст — наприклад, половину речення або слова без граматичної завершеності. У таких випадках ембеддинг може бути менш точним і не відображати справжній сенс тексту. Semantic chunking уникає цього, бо об’єднує речення до певного ліміту слів, зберігаючи їх цілісність.

3. Як розмір overlap впливає на кількість чанків і покриття тексту?

Overlap - це компроміс між кількістю чанків і повнотою покриття тексту.

- Великий overlap - більше дублювання між чанками, але менше шансів втратити важливу інформацію на межі. Це корисно, якщо ключові слова чи фрази можуть опинитися на стику двох чанків.
- Малий overlap - менше дублювання, менше чанків, але є ризик, що частина контексту "загубиться" між чанками.
- Нульовий overlap - найменше чанків, але найбільший ризик втрати сенсу на межах.

Отже, overlap допомагає зберегти контекст і робить пошук більш надійним, але збільшує кількість ембеддингів і навантаження на базу.

# Частина 5 — Гібридний пошук

1. Який метод дав кращий результат і чому?

BM25 показав релевантні результати для точних термінів — наприклад, запит "BERT fine-tuning" повернув статті з ключовим словом fine-tuning у назві. Це очікувано, бо BM25 шукає точні збіги слів.
Векторний пошук повернув інші статті, які семантично близькі, але не містять точних термінів. Наприклад, для "BERT fine-tuning" він знайшов роботи про оптимізацію та фазові переходи, які мають схожий контекст, але не точний збіг.
Гібридний пошук (RRF) поєднав обидва підходи: у топ-5 опинилися і статті з точним словом fine-tuning, і семантично близькі роботи. Це робить видачу більш збалансованою.

Висновок: гібридний метод дав кращий результат, бо врахував і точні збіги, і семантичну близькість.

2. Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів, і чому?

Так, наприклад: для запиту "Yann LeCun convolutional networks" у гібридному пошуку з’явився документ "Optimization in Gradient Networks", якого не було в топ-5 ні BM25, ні векторного пошуку.
Це сталося тому, що RRF враховує позицію документа в обох списках. Якщо документ був на 6–10 місці в BM25 і водночас у топ-10 векторного пошуку, його сумарний RRF‑бал може підняти його у фінальний топ-5.

Висновок: гібридний пошук може "витягнути" документи, які не потрапили у топ-5 окремих методів, але мають помірно високі позиції в обох.

3. Як зміна параметра k в RRF впливає на видачу (наприклад, k=60 vs k=1)?

Велике k (наприклад, 60) - внесок кожного методу стає більш "плавним". Документи з нижчих позицій теж отримують шанс піднятися, і видача стає більш збалансованою між BM25 та векторним пошуком.

Маленьке k (наприклад, 1) - сильно підсилює документи з високим рангом у будь-якому методі. Топ-5 буде більше схожим на результати одного з методів (того, де документ був на першому місці).

У нашому випадку при k=60 ми бачимо, що гібридний пошук включив документи з обох списків. Якби k було меншим, топ-5 гібридного пошуку майже повністю збігався б із BM25 або векторним пошуком.

Висновок: параметр k контролює баланс між "злиттям" списків і "домінуванням" одного методу. Велике k робить видачу більш різноманітною, мале k - більш "жорсткою" і схожою на один метод.

# Частина 6 — Аналіз і висновки

1. Семантичний пошук vs BM25. Наведіть конкретні приклади запитів із вашої роботи, де кожен метод виграв. Сформулюйте загальне правило: для яких типів запитів варто надати перевагу кожному з них?

У моїх експериментах добре видно різницю між цими методами. Наприклад, запит "BERT fine-tuning" дав релевантні результати у BM25, бо він шукає точні збіги термінів — у топі опинилися статті з ключовим словом fine-tuning у назві. Векторний пошук, навпаки, повернув роботи про оптимізацію та фазові переходи, які семантично близькі, але не містять точних термінів. Інший приклад — запит "making computers understand human emotions from text": BM25 не знайшов нічого релевантного, бо таких точних слів у корпусі немає, а векторний пошук повернув статті про аналіз тексту та моделі для розпізнавання сигналів.
Загальне правило: BM25 варто використовувати для точних термінів, абревіатур, імен авторів чи специфічних назв методів. Семантичний пошук краще підходить для перефразувань, описових запитів і випадків, коли користувач не знає точних ключових слів.

2. Вплив розміру чанка. Що відбувається з якістю пошуку, якщо чанк занадто маленький (10–15 слів)? Якщо занадто великий (500+ слів)? Чи є оптимальний розмір або він залежить від задачі?

Якщо чанк занадто маленький (10-15 слів), модель отримує уривок без контексту. Ембеддинг відображає лише частину думки, і пошук стає «шумним»: результати можуть бути випадковими, бо модель не бачить повної семантики. Якщо чанк занадто великий (500+ слів), він охоплює багато різних ідей, і ембеддинг стає "усередненим". Це знижує точність пошуку, бо модель не може виділити конкретну тему.
Оптимальний розмір залежить від задачі: для наукових статей добре працюють чанки 150-250 слів (або 2-3 абзаци), бо вони достатньо довгі для контексту, але не надто великі, щоб втратити фокус. Для діалогів чи коротких текстів чанки можуть бути меншими.

3. Невідповідна метрика. Що сталося б, якби ми створили індекс Pinecone з метрикою euclidean (L2), але використовували модель, яка повертає нормалізовані вектори? Обґрунтуйте відповідь математично: виведіть зв’язок між L2 і cosine для одиничних векторів.

Якби ми створили індекс Pinecone з метрикою euclidean (L2), але використовували нормалізовані вектори (довжина = 1), то результати були б еквівалентні cosine similarity.
Математично: для двох одиничних векторів 𝑢 і 𝑣,

$$
\|u - v\|^2 = \|u\|^2 + \|v\|^2 - 2(u \cdot v) = 2 - 2\cos(u, v)
$$

Тобто мінімізація L2‑відстані еквівалентна максимізації косинусної схожості.
Висновок: якщо ембеддинги нормалізовані, то вибір між cosine і L2 не змінює порядок результатів. Але якщо ембеддинги не нормалізовані, L2 буде враховувати довжину вектора і може спотворити семантику.

4. Обмеження Pinecone Starter. З якими обмеженнями безкоштовного тіру ви зіткнулися (або могли б зіткнутися)? Як би ви вирішили задачу, якби датасет був не 10000, а 10 мільйонів статей?

У безкоштовному тарифі Pinecone є кілька обмежень: максимум 1 індекс, до 100_000 векторів, обмежена кількість запитів на секунду. Це достатньо для навчальних завдань, але не для реальних систем із мільйонами документів.
Якби датасет був не 10_000, а 10 мільйонів статей, довелося б:

- перейти на платний тариф Pinecone або іншу масштабовану векторну базу (Qdrant, Weaviate, Milvus);
- використовувати шардінг і розподілені індекси;
- застосувати IVF/PQ або інші методи approximate nearest neighbor (ANN), щоб зменшити обчислювальні витрати;
- зберігати повні тексти окремо (наприклад, у базі даних), а у Pinecone тримати лише ембеддинги й метадані.

Висновок: Pinecone Starter підходить для навчання й прототипів, але для продакшн‑масштабів потрібні платні тарифи або самостійне розгортання open‑source рішень.

# Вивід кожного скрипту (скріншот терміналу або вставлений текст)

## 01_prepare_data.py

```
Читаємо датасет: 10000it [00:00, 114102.78it/s]

Завантажено статей:10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay of a Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'BalázsC., BergerE. L., NadolskyP. M., YuanC. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено в data/arxiv_subset.parquet
```

## 02_embed.py

```
Batches: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 157/157 [13:12<00:00,  5.05s/it]
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.0000
Ембеддинги збережено у embeddings/embeddings.npy
```

## 03_load_to_pinecone.py

```
Завантаження в Pinecone: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 50/50 [00:57<00:00,  1.14s/it]
Усього векторів в індексі: 10000
```

## 04_search.py

```
🔎 Запит: teaching machines to recognize objects in pictures
- Capturing knots in polymers (cond-mat.soft, 2007.0)
  Abstract: This paper visualizes a knot reduction algorithm...

- Symbolic sensors : one solution to the numerical-symbolic interface (physics.ins-det, 2007.0)
  Abstract: This paper introduces the concept of symbolic sensor as an extension of the
smart sensor one. Then, the links between the physical world and the symbolic
one are introduced. The creation of symbols is...

- The Mathematics (math.HO, 2007.0)
  Abstract: This is an essay that considering the knowledge structure and language of a
different nature, attempts to build on an explanation of the object of study
and characteristics of the mathematical science...

- Modeling the field of laser welding melt pool by RBFNN (physics.comp-ph, 2007.0)
  Abstract: Efficient control of a laser welding process requires the reliable prediction
of process behavior. A statistical method of field modeling, based on
normalized RBFNN, can be successfully used to predic...

- Why should anyone care about computing with anyons? (quant-ph, 2007.0)
  Abstract: In this article we present a pedagogical introduction of the main ideas and
recent advances in the area of topological quantum computation. We give an
overview of the concept of anyons and their exoti...


🔎 Запит: reinforcement learning

🔎 Запит: machine learning
- A neural network approach to ordinal regression (cs.LG, 2007.0)
  Abstract: Ordinal regression is an important type of learning, which has properties of
both classification and regression. Here we describe a simple and effective
approach to adapt a traditional neural network ...

- An Adaptive Strategy for the Classification of G-Protein Coupled
  Receptors (cs.AI, 2007.0)
  Abstract: One of the major problems in computational biology is the inability of
existing classification models to incorporate expanding and new domain
knowledge. This problem of static classification models is...

- A Novel Model of Working Set Selection for SMO Decomposition Methods (cs.LG, 2007.0)
  Abstract: In the process of training Support Vector Machines (SVMs) by decomposition
methods, working set selection is an important technique, and some exciting
schemes were employed into this field. To improve...

- Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach (math.ST, 2007.0)
  Abstract: Functional data analysis is a growing research field as more and more
practical applications involve functional data. In this paper, we focus on the
problem of regression and classification with funct...

- Bayesian Approach to Neuro-Rough Models (cs.AI, 2007.0)
  Abstract: This paper proposes a neuro-rough model based on multi-layered perceptron and
rough set. The neuro-rough model is then tested on modelling the risk of HIV
from demographic data. The model is formulate...


📌 Локальні результати:
Cosine similarity:
- Capturing knots in polymers (2007)
- Symbolic sensors : one solution to the numerical-symbolic interface (2007)
- The Mathematics (2007)
- Modeling the field of laser welding melt pool by RBFNN (2007)
- Python for Education: Computational Methods for Nonlinear Systems (2007)

Dot product:
- Capturing knots in polymers (2007)
- Symbolic sensors : one solution to the numerical-symbolic interface (2007)
- The Mathematics (2007)
- Modeling the field of laser welding melt pool by RBFNN (2007)
- Python for Education: Computational Methods for Nonlinear Systems (2007)

L2 distance:
- Capturing knots in polymers (2007)
- Symbolic sensors : one solution to the numerical-symbolic interface (2007)
- The Mathematics (2007)
- Modeling the field of laser welding melt pool by RBFNN (2007)
- Python for Education: Computational Methods for Nonlinear Systems (2007)
```

## 05_chunking.py

```
Fixed: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 30/30 [00:06<00:00,  4.45it/s]
Semantic: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████| 30/30 [00:05<00:00,  5.51it/s]
✅ Чанки завантажено у Pinecone
```

## 06_hybrid_search.py

```
🔎 Запит: BERT fine-tuning

BM25 топ-5:
- The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
  Constraints and the Largest LEP Higgs Event Excess (2007) [score=11.5017]
- Fine-Tuning in Brane-antibrane Inflation (2007) [score=9.5047]
- Conformal dynamics in gauge theories via non-perturbative
  renormalization group (2007) [score=8.0545]
- Inverse Monte-Carlo determination of effective lattice models for SU(3)
  Yang-Mills theory at finite temperature (2007) [score=7.3391]
- Eternal Inflation is "Expensive" (2007) [score=6.9883]

Vector топ-5:
- Misere quotients for impartial games: Supplementary material (2007) [score=0.8645]
- Introduction to Phase Transitions in Random Optimization Problems (2007) [score=0.8533]
- Abstract Convexity and Cone-Vexing Abstractions (2007) [score=0.8500]
- The Compositions of the Differential Operations and Gateaux Directional
  Derivative (2007) [score=0.8481]
- Experimental local realism tests without fair sampling assumption (2007) [score=0.8473]

Hybrid (RRF) топ-5:
- The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
  Constraints and the Largest LEP Higgs Event Excess (2007) [rrf_score=0.0164]
- Misere quotients for impartial games: Supplementary material (2007) [rrf_score=0.0164]
- Fine-Tuning in Brane-antibrane Inflation (2007) [rrf_score=0.0161]
- Introduction to Phase Transitions in Random Optimization Problems (2007) [rrf_score=0.0161]
- Conformal dynamics in gauge theories via non-perturbative
  renormalization group (2007) [rrf_score=0.0159]

🔎 Запит: Yann LeCun convolutional networks

BM25 топ-5:
- On Punctured Pragmatic Space-Time Codes in Block Fading Channel (2007) [score=13.4827]
- Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary
  Codes (2007) [score=13.3659]
- Response of degree-correlated scale-free networks to stimuli (2007) [score=8.2349]
- Numerical evaluation of the upper critical dimension of percolation in
  scale-free networks (2007) [score=7.6366]
- On Automorphism Groups of Networks (2007) [score=7.5805]

Vector топ-5:
- Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach (2007) [score=0.8479]
- The Netsukuku network topology (2007) [score=0.8431]
- The Compositions of the Differential Operations and Gateaux Directional
  Derivative (2007) [score=0.8429]
- Modeling the field of laser welding melt pool by RBFNN (2007) [score=0.8346]
- Adaptive classification of temporal signals in fixed-weights recurrent
  neural networks: an existence proof (2007) [score=0.8314]

Hybrid (RRF) топ-5:
- Optimization in Gradient Networks (2007) [rrf_score=0.0303]
- On Punctured Pragmatic Space-Time Codes in Block Fading Channel (2007) [rrf_score=0.0164]
- Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach (2007) [rrf_score=0.0164]
- Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary
  Codes (2007) [rrf_score=0.0161]
- The Netsukuku network topology (2007) [rrf_score=0.0161]

🔎 Запит: making computers understand human emotions from text

BM25 топ-5:
- An Automated Evaluation Metric for Chinese Text Entry (2007) [score=18.2706]
- On the Development of Text Input Method - Lessons Learned (2007) [score=17.1435]
- Towards Understanding the Origin of Genetic Languages (2007) [score=16.6411]
- Detecting anchoring in financial markets (2007) [score=12.0869]
- Database Manipulation on Quantum Computers (2007) [score=11.8141]

Vector топ-5:
- Opinion Dynamics and Sociophysics (2007) [score=0.8287]
- On the Development of Text Input Method - Lessons Learned (2007) [score=0.8228]
- Extracting the hierarchical organization of complex systems (2007) [score=0.8092]
- Novelty and Collective Attention (2007) [score=0.8028]
- Narratives within immersive technologies (2007) [score=0.8021]

Hybrid (RRF) топ-5:
- On the Development of Text Input Method - Lessons Learned (2007) [rrf_score=0.0323]
- An Automated Evaluation Metric for Chinese Text Entry (2007) [rrf_score=0.0164]
- Opinion Dynamics and Sociophysics (2007) [rrf_score=0.0164]
- Towards Understanding the Origin of Genetic Languages (2007) [rrf_score=0.0159]
- Extracting the hierarchical organization of complex systems (2007) [rrf_score=0.0159]
```

# Порівняльна таблиця методів пошуку (Частина 5)

| Запит                                                    | BM25 (топ-результат)                                    | Векторний пошук (топ-результат)                               | Гібридний пошук (топ-результат)                                   |
| -------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------- |
| **BERT fine-tuning**                                     | _The NMSSM Solution to the Fine-Tuning Problem_ (2007)  | _Misere quotients for impartial games_ (2007)                 | _The NMSSM Solution to the Fine-Tuning Problem_ (2007)            |
| **Yann LeCun convolutional networks**                    | _On Punctured Pragmatic Space-Time Codes_ (2007)        | _Multilayer Perceptron with Functional Inputs_ (2007)         | _Optimization in Gradient Networks_ (2007)                        |
| **Making computers understand human emotions from text** | (майже нерелевантні результати, бо немає точних збігів) | Статті про аналіз тексту та моделі для розпізнавання сигналів | Поєднання: частина релевантних семантичних статей + кілька з BM25 |
