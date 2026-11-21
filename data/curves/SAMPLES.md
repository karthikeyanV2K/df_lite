# What each model learned by itself

Same 20 registered prompts, greedy decoding, max_new 200, seed 777123, same tokenizer (sha256 26b1f9c6…), same checkpoints P4 and P5 used. The craft set is the P4 read's own artefact; the base set was generated locally on CPU with the identical script (`eval/sample_text.py`).

## Objective markers (greedy, averaged over the 20 prompts)
| marker | 44M base | 126M craft |
|---|---|---|
| words per completion | 176 | 166 |
| distinct-1 (type/token) | 0.127 | 0.150 |
| distinct-2 | 0.163 | 0.189 |
| distinct-3 | 0.179 | 0.208 |
| sentences per completion | 6.6 | 9.2 |
| words per sentence | 80.5 | 47.0 |
| completions that loop one sentence | 12/20 | 10/20 |
| completions with >20% one repeated trigram | 3/20 | 2/20 |

`distinct-2`/`distinct-3` are the fraction of unique 2-/3-grams: how much of the text is new rather than repeated. A model that has learned phrases will fall apart on distinct-3 even when the prose looks fluent. `loops one sentence` counts completions where the same sentence appears more than half the time - the greedy-collapse failure mode.

## Do the two models write the same text?

- **0 of 20 greedy completions are identical** (identical count: 0/20).
- **The two models diverge at the first generated token.** The identical character prefix runs 0–46 characters (median 5) — in most cases the very first word after the prompt.
- The shared prompt is the only thing they agree on; after that they are different models writing different text.

| prompt | first divergence (craft) | first divergence (base) |
|---|---|---|
| `The history of the Roman Empire begins` | 'his week, with the Roman Empire being ' | 'oday, with the rise of Christianity, t' |
| `In a small village by the sea,` | 'aught children how to fish and how to ' | 'ook a cup of coffee and put it in the ' |
| `The scientist looked at the data and s` | 'We don\'t know what happened." "We don\'' | ' the researchers said, "they were very' |
| `Once upon a time, there was a` | 'wearing white clothing around your nec' | '“a man who loved one another.” It was ' |
| `The capital of France is` | 'a French city, but it is also an indus' | 'known as France. Its name is derived f' |
| `Water boils at` | ' temperatures below freezing point, so' | 'op a boiling water boiling point, caus' |
| `The quick brown fox` | 'also known as the fox, is a medium-siz' | 'hence the name of the game is “Cheetah' |
| `Dear diary, today I` | 'hought I would share with you my favor' | 'ell you that I am the only person who ' |
| `The company reported quarterly earning` | 'revenue of $2.5 billion. The company r' | 'sales of $1.04 billion in 2010, up fro' |
| `To make a good cup of tea, first` | ' thing in the morning is drinking it, ' | ', make an ice cream cup with a little ' |
| `The mountain range stretched across` | 'continents, from southern France to so' | 'rivers from the northwest to the south' |
| `In 1969, humans first` | 'ook up residence in the Sahara Desert,' | 'ried to kill a human being by killing ' |
| `The recipe calls for two cups of` | 'per day to provide your body with all ' | 'each day. The tea is then added to the' |
| `My grandmother always told me that` | ', if you don’t have your own, your gra' | ' this was my birthday. I was so happy ' |
| `The train arrived at the station` | ' the next morning. It was then a full ' | '’s main station, where it was supposed' |
| `Scientists have discovered that` | 'iny pieces of DNA can make up a protei' | 'here are many kinds of bacteria that l' |
| `The lawyer opened the folder and` | "lawyer's manuscript. The copy was then" | 'copy. The copy was taken from the copy' |
| `On a cold winter morning,` | '’ll be ready to go and get some fresh ' | "'re not going to get any better, eithe" |
| `The football match ended` | 'into the game by scoring five goals an' | 'on the ground and have it back on the ' |
| `The novel begins with a description of` | '"tree" of "a man who lives in an apart' | 'text, first by an introduction to the ' |

## Reading

- **Both models collapse under greedy decoding, and that is the dominant failure mode of both.** 10/20 craft completions and 12/20 base completions loop the same sentence more than half the time. Greedy decoding is pathological for a small LM; treat these as a diagnostic, not as the model's typical output.
- **The craft model's sentences are better formed.** At the same completion length (166 vs 176 words) the craft model closes 9.2 sentences to the base's 6.6 - 47 words per sentence against 80. The base's long 'sentences' are run-ons that never reach a full stop; the craft's are bounded clauses with terminal punctuation.
- **The craft loops on elaborate content; the base loops on small connectives.** Craft: 'The Roman Empire was founded by Constantine I in A.D. 330, after which Constantine I was deposed emperor by Constantine I in A.D. 330.' Base: 'and then put it in the cupboard, and then put it in the cupboard.' The first is a broken factual claim; the second is a broken conjunction.
- **At temperature 1.0 the difference shows as span length and structure, not vocabulary.** The craft writes long dependent clauses with invented but name-like entities ('Adelil ... Musinga Peak ... a Hacienda Trang'), quote-and-attribution patterns and list/heading structure. The base writes short grammatical spans with nonsense compounds ('Ycity', 'life-glacial journey', 'monor of hydrated soybeans') and more list-like fragments.
- **Surface diversity statistics do not separate them.** distinct-2 is 0.189 vs 0.163 on greedy and 0.982 vs 0.976 at temperature 1. If you only measured n-gram diversity you would conclude the two models are the same size. The difference is in what the spans *are*.
- **Both learned the same corpus-level devices.** Both emit quotation marks with attribution - the base produces 'Dr. Seuss said he hopes to see if the study could lead to new drugs that could help people who are at risk of developing cancer', the craft produces '"We don't know what happened," he said' - both mimic list and heading layouts, and both invent plausible-but-wrong proper nouns. That is the corpus showing through, not a capability either model has.

### Caveats

- 20 prompts, one seed, one decoding setting per mode. This is descriptive, not a benchmark, and not a quality rating.
- Greedy is the mode in which both models look worst; the temperature-1 comparison is *not* paired (different RNG streams: CUDA for the craft run, CPU for the base run), so read it as illustration, not as a controlled contrast.
- The craft's greedy text was generated on GPU (P4's read) and the base's on CPU. Greedy is deterministic *within* a device, but CPU and GPU floating-point differ slightly, so a near-tied argmax could in principle differ; prompts, seed, max_new and code path are identical.
- These are the same checkpoints P4 and P5 measured: craft step 45,000 (125,854,464 params) and base step 45,000 (43,724,288 params).
- The 44M model's 2026-11-14 generations in `kaggle/out_gen/` show spaces between characters. That is the `decoder=None` bug recorded in `AUDIT.md` §9, fixed on 2026-11-14; these samples are generated after the fix through the same code path as the craft's.

## Side by side, greedy

### 1. `The history of the Roman Empire begins`

**44M base**

> today, with the rise of Christianity, the rise of Christianity and the rise of Christianity. The Roman Empire was founded on a Roman Empire which had existed since the Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded on a Roman Empire which had existed since its founding as Roman Empire. The Roman Empire was founded

**126M craft**

> this week, with the Roman Empire being conquered by the Roman Empire. The Roman Empire was founded by Roman Emperor Constantine I, who was Emperor Constantine I's successor. The Roman Empire was founded by Constantine I in A.D. 330, after which Constantine I was deposed emperor by Constantine I in A.D. 330. The Roman Empire was founded by Constantine I in A.D. 330, after which Constantine I was deposed emperor by Constantine I in A.D. 330. The Roman Empire was founded by Constantine I in A.D. 330, after which Constantine I was deposed emperor by Constantine I in A.D. 330. The Roman Empire was founded by Constantine I in A.D. 330, after which Constantine I was deposed emper

### 2. `In a small village by the sea,`

**44M base**

> they took a cup of coffee and put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cupboard, and then put it in the cup

**126M craft**

> they taught children how to fish and how to fish the sea and how to fish and how to fish the sea.
> Children learned to fish and how to fish and how to fish and how to fish the sea and how to fish and how to fish the sea and how to fish and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the sea and how to fish the

### 3. `The scientist looked at the data and said,`

**44M base**

> " the researchers said, "they were very interested in the results."
> The researchers also said they hope to see if the study could lead to new drugs that could help people who are at risk of developing cancer.
> "We hope to see if we can develop drugs that could help people who are at risk of developing cancer," Dr. Seuss said. "We hope to see if we can develop drugs that could help people who are at risk of developing cancer."
> Dr. Seuss said he hopes to see if we can develop drugs that could help people who are at risk of developing cancer.
> "We hope to see if we can develop drugs that could help people who are at risk of developing cancer," he said. "We hope to see if we can develop drugs that could help people who are at risk of developing cancer."
> Dr. Seuss said he hopes to see if we can develop drugs that could help people who are at risk of developing cancer.
> "We hope to see if we can develop drugs that could help people who are at risk of developing cancer," he said. "We hope to see if we can develop drugs that could help people who are

**126M craft**

> "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what happened," he said. "We don't know what happened."
> "We don't know what

### 4. `Once upon a time, there was a`

**44M base**

> tradition of “a man who loved one another.” It was in fact the most famous of the “Fathers of the Church.” It was in fact the most famous of the “Fathers of the Church.” It was in fact the most famous of the Fathers of the Church.
> And it was the Fathers of the Church that were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they were in charge of the Church, and they

**126M craft**

> tradition of wearing white clothing around your neck to protect your eyes from sunlight. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction. The color was so white that it could not be seen from any direction

### 5. `The capital of France is`

**44M base**

> today known as France. Its name is derived from the French word for “a city in France.” The French word for “a city in France” is “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “France” or “““““” or “France” or “France” or “France”

**126M craft**

> today a French city, but it is also an industrial city, with many industries being located in it.
> The city is located in the center of France, and is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city.
> The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city.
> The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city.
> The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city. The city is surrounded by several rivers which flow into the city.
> The city is surrounded by several rivers which flow into the city. The city is surrounded by

### 6. `Water boils at`

**44M base**

> op a boiling water boiling point, causing the boil to become hot and hot. The boiling water boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point. The boiling point is called boiling point

**126M craft**

> temperatures below freezing point, so the water boils more quickly than it does at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature.
> Water boils more quickly than boiling water at room temperature

### 7. `The quick brown fox`

**44M base**

> , hence the name of the game is “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game is played on a variety of different levels, from “Cheetah” to “Cheetah”. The game

**126M craft**

> , also known as the fox, is a medium-sized fox with dark brown fur on the head, chest, and chest. The fox is found from southern Canada to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico to southern Mexico. The fox is found from southern Mexico to southern Mexico, and from southern Mexico

### 8. `Dear diary, today I`

**44M base**

> tell you that I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am the only person who can read my books and I know I am

**126M craft**

> thought I would share with you my favorite quote from my favorite author, Dr. Seuss, who wrote “I don’t know what I want to say, but I do know what I want to say.” I hope you enjoyed it!
> Dr. Seuss is a Professor of Psychology at UCLA. He is the author of “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “A Funny Story,” “

### 9. `The company reported quarterly earnings of`

**44M base**

> total sales of $1.04 billion in 2010, up from $1.04 billion in 2010. The company also reported sales of $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04 billion in 2010, up from $1.04

**126M craft**

> total revenue of $2.5 billion. The company reported revenue of $2.5 billion.
> According to a report by Bloomberg Businessweek, U.S. earnings rose by $1.2 billion in quarterly earnings from 2010 to 2011, while earnings per share rose by $1.4 billion. The company reported revenue of $1.4 billion in quarterly earnings from 2010 to 2011, while earnings per share rose by $1.4 billion.
> According to Bloomberg Businessweek, U.S. earnings rose by $1.4 billion in quarterly earnings from 2010 to 2011, while earnings per share rose by $1.4 billion.
> According to Bloomberg Businessweek, U.S. earnings rose by $1.4 billion in quarterly earnings from 2010 to 2011, while earnings per share rose by $1.4 billion.
> According to Bloomberg Businessweek, U.S. earnings rose by $1.4 billion in quarterly earnings from 2010

### 10. `To make a good cup of tea, first`

**44M base**

> , make an ice cream cup with a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little bit of sugar and a little

**126M craft**

> thing in the morning is drinking it, then after lunch, after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner, or after dinner,

### 11. `The mountain range stretched across`

**44M base**

> two rivers from the northwest to the southwest. The river was named after Sir William Burns, who was the first British explorer to reach the mountains during the 18th century.
> The first recorded use of the name was in 1691 by Sir William Burns, who described the mountain range as "a mountain range that stretches over an area of about 1,500 square miles." The name was later changed to "Mount Rainier" to refer to the mountain range that stretched over an area of about 1,500 square miles.
> In 1838, William Burns described the mountain range as "a mountain range that stretches over an area of about 1,500 square miles." The name was later changed to "Mount Rainier" to refer to the mountain range that stretches over an area of about 1,500 square miles.
> In 1838, William Burns described the mountain range as "a mountain range that stretches over an area of about 1,500 square miles." The name was changed to "Mount Rainier" to

**126M craft**

> two continents, from southern France to southern France. In the 18th century, it was a major source of water for irrigation purposes. In the 18th century, it was a major source of water for irrigation purposes. In the 19th century, it was a major source of water for irrigation purposes. In the 20th century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrigation purposes. In the 21st century, it was a major source of water for irrig

### 12. `In 1969, humans first`

**44M base**

> tried to kill a human being by killing him, but he never did so and he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so he never did so

**126M craft**

> took up residence in the Sahara Desert, where they were able to grow crops without being exposed to water. The Sahara Desert is located in the southern part of the Sahara Desert, between Sahara National Park and Sahara National Park. The Sahara Desert is located in the southern part of the Sahara Desert, between Sahara National Park and Sahara National Park. The Sahara Desert is located in the southern part of the Sahara Desert, between Sahara National Park and Sahara National Park. The Sahara Desert is located in the southern part of the Sahara Desert, between Sahara National Park and Sahara National Park. The Sahara Desert is located in the southern part of the Sahara Desert, between Sahara National Park and Sahara National Park. The Sahara Desert is located in the southern part of the S

### 13. `The recipe calls for two cups of`

**44M base**

> tea each day. The tea is then added to the tea cup and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a towel. The tea is then placed in a towel and placed in a tow

**126M craft**

> tea per day to provide your body with all the essential nutrients that it needs to function properly.
> 1. Coffee Tea – This is a natural and healthy alternative to coffee. Coffee contains caffeine, which helps your body absorb calcium and phosphorous. It’s also rich in antioxidants that help protect your cells from damage.
> 2. Coffee Tea – This is a natural and healthy alternative to coffee. Coffee contains caffeine, which helps your body absorb calcium and phosphorous.
> 3. Coffee Tea – This is a natural and healthy alternative to coffee. Coffee contains caffeine, which helps your body absorb calcium and phosphorous.
> 4. Coffee Tea – This is a natural and healthy alternative to coffee. Coffee contains caffeine, which helps your body absorb calcium and phosphorous.
> 5. Coffee Tea – This is a natural and healthy alternative to coffee. Coffee contains caffeine, which helps your body absorb calcium and phosphorous.
>

### 14. `My grandmother always told me that`

**44M base**

> this was my birthday. I was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to be here. My grandmother was so happy to

**126M craft**

> , if you don’t have your own, your grandmother will never be your grandmother.”
> “I don’t know what your grandmother was, but I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great mother.”
> “I know she was a great

### 15. `The train arrived at the station`

**44M base**

> ’s main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to be the main station, where it was supposed to

**126M craft**

> the next morning. It was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from St. Louis to Chicago. The station was then a full day's journey from Chicago. The station was then a full day's journey from Chicago. The station was then a full day's journey from Chicago. The station was then a full day's journey from Chicago. The station was then a full day's journey from Chicago. The station was then a full day's journey from Chicago

### 16. `Scientists have discovered that`

**44M base**

> there are many kinds of bacteria that live in the intestines of animals and humans. One of these bacteria is called phytoplankton, which are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organisms that live in the intestines of animals and humans. Phytoplankton are microscopic organism

**126M craft**

> tiny pieces of DNA can make up a protein called an enzyme called an enzyme. Scientists have now discovered that a protein called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme called an enzyme

### 17. `The lawyer opened the folder and`

**44M base**

> there was a copy of the copy.
> The copy was taken from the copy on behalf of Jim Bowie, who had been a member of the FBI and was responsible for copying the copy.
> The copy was taken from the copy on behalf of Jim Bowie, who had been a member of the FBI and was responsible for copying the copy.
> The copy was taken from the copy on behalf of Jim Bowie, who had been a member of the FBI and was responsible for copying the copy.
> The copy was taken from the copy on behalf of Jim Bowie, who had been a member of the FBI and was responsible for copying the copy.
> The copy was taken from the copy on behalf of Jim Bowie, who had been a member of the FBI and was responsible for copying the copy.
> The copy was taken from the copy on behalf of Jim Bowie, who had been a member of the FBI and was responsible for copying the copy.
> The cop

**126M craft**

> there was a copy of the lawyer's manuscript. The copy was then sent to the attorney for review and approval. The attorney was able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to convince the attorney and the attorney were able to

### 18. `On a cold winter morning,`

**44M base**

> they're not going to get any better, either.
> And yet, it's not just the snow that makes you feel better, it's also your body's ability to heal itself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off disease and protect yourself, your ability to fight off diseas

**126M craft**

> they’ll be ready to go and get some fresh air, so they’ll be ready to go and get some fresh air.
> It’s a good thing to have some fresh air and some fresh air, but it’s not always easy to get a good night’s sleep and get a good night’s sleep.
> It’s also important to remember that sleep is important and it’s important to get a good night’s sleep and get a good night’s sleep.
> It’s also important to remember that sleep is important and it’s important to get a good night’s sleep and get a good night’s sleep.
> It’s also important to remember that sleep is important and it’s important to get a good night’s sleep and get a good night’s sleep.
> It’s also important to remember that sleep is important and it’s important to get a good night’s sleep and get a good night’s sleep and get a good night’s sleep.
> It’s also important to remember that sleep is important and it’s important to get a good night’s sleep and get a good night’s sleep and get a good night’s sleep and get a good night’s sleep and get a good night’s sleep and get a good night’s sleep and get a good

### 19. `The football match ended`

**44M base**

> two weeks ago. The team was able to get back on the ground and have it back on the ground, with the team now in full swinging mode.
> "We were able to get back on the ground and have it back on the ground," Bob said. "We were able to get back on the ground and have it back on the ground."
> Bob said he hopes the team will continue to play for the next few weeks.
> "We hope the team will continue to play for the next few weeks," Bob said. "We hope the team will continue to play for the next few weeks."The BBC has announced it has launched a new series of new features for the new series: a new version of The BBC Show, featuring new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the series including new features from the

**126M craft**

> two weeks ago. The team was able to get back into the game by scoring five goals and scoring five assists.
> "We were able to get back into the game by scoring five goals and scoring five assists," coach Jeff Brown said. "We were able to get back into the game by scoring five goals and scoring five assists."
> Brown said he hopes the team will continue to play in the NFL next season.
> "We want to play in the NFL next year," Brown said. "We want to play in the NFL next year."
> Brown said he hopes the team will play in the NFL next year.
> "We want to play in the NFL next year," Brown said. "We want to play in the NFL next year."
> Brown said he hopes the team will play in the NFL next year.
> "We want to play in the NFL next year," Brown said. "We want to play in the NFL next year."
> Brown said he hopes the team will play in the

### 20. `The novel begins with a description of`

**44M base**

> the
> text, first by an introduction to the characters, then by an introduction to the characters. It
> begins with an introduction to the characters that are being described, then by an introduction
> into the characters. In this way, the characters are introduced to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described, then by an introduction to the characters that are
> being described

**126M craft**

> the
> "tree" of "a man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who lives in an apartment with a
> man who liv

## Temperature-1.0 samples (illustrative only, NOT paired)

The two runs draw from different RNG streams (CUDA generator for the craft run, CPU generator for the base run), so these are not matched draws. They are here to show what each model's distribution looks like away from the greedy mode.

### 1. `The history of the Roman Empire begins`

**44M base**

> today: it was in the Middle Ages, in the Reign of Tiberius. The city was known as a polite society. The Roman immigration reigned in Europe during the war of 1444, fortified with many frescoes for saints to trade and occupy. Christians obtained a humidity (Proforage of the increase) to possess ornaments (Latin and astropyon) that prevented the anemone from growing through the dried wine. Among the Greeks occurs in the Old Testament. (It concernes the festivals of Judas II.).
> 6 Pictures: Click Here To Read More Weekly
> Here in the New Kingdom, four divine animals (the sauron, queen, and diurnal animals) descended from one another. Translated around 1498, this is another list of animals in honor of the emperormate. The tiny creature (gilled whale) has four horns with large pellets (and animals from men) and an olive tail

**126M craft**

> twenty years after the death of the emperor.
> - The Roman legends
> |B. Ecclesiastical History :
> The Romans occupied the point where the Roman Empire emerged on their account. Giuseppe nearest the fortress rules, during his inauguration on July 4. He is accompanied in his journey to the city of Guernica, after which Epiphanius (titular Gaius) put himself in charge of procession. Twenty-eight brothers were crowned at Brignare. Vespasian's establishment of dominion gives oracular feeling for the Roman Rite (clergy).
> The history of imperial numbers and theology of Hierapolis starts with the demise of the hereditarian borrow mongers, treaser of the king just before him, and that of his father, the prophet Penelope, saint of a good sentence. In nine key provinces in the wake of this threat and even the eleventh for my. The highest point seems to lie in , A

### 2. `In a small village by the sea,`

**44M base**

> together with your son, Ycity, will be a part of that life-glacial journey. Making use of clear ocean, ship bases and an axe to generate moisture, warmth, and warm water, these mariners will descend on every corner. Removing an anchor faithfully leads to a great pilgrimage, like the one that comes with a tradition!
> The sea will begin to keep expanding along the current bank and each car carrying turned flag haunts only a moment of comfort.
> Shaft otherapy helps you to regain the manoeuvre not only because it refragments the parts, and it has in fact been suggested further to restore a tremendous tension of youth. What will surprise that consciousness? The boat s down play no small role, as the generation of new men, however, might possibly increase human understanding, since such is the.Rolling was recorded in the fall, 557 years BES Amsterdam follows 187 years in New York and Wicklow join at the Branco Field Series

**126M craft**

> Adelil was the daughter of a small Christian family of M.H., who had her first wife from a site Musinga Peak by a Hacienda Trang.
> Adelil was, for many years, ardent supporter of Robert Frost who was JoAnn Allen Cousin's first political friend. Together they invested plentifully in public funds. On January 9th, 1797 Frost was elected president of the Alien and Commercial Party (apparently the normal period of governmental political life period) as first Baltimore mayor and finally, after being able, a Mestizo candidate for the presidency. Anna died in Harmsden, Md., on the day Adelil is elected to the presidency -- in slave trading. The Mestizo Party never embraced any Alien political doctrine, but foundered in in 1799 through organization of the interest-shifting and Alien Movement in New Orleans,

### 3. `The scientist looked at the data and said,`

**44M base**

> “Then for short period before there was any monor of hydrated soybeans. This is the absolute of the pack.” and“i didn’t do the research in reporting the success. And yet there was also a volume of chunks of grain used for rye in which an array of neurotrophic cells was produced in the same cell.”
> It seemed that gold is bad for this device as its “crystal” such as “shrimp not sown deep until perhaps a few days, a lot of birds that mine use them to cook.” a material that was possible to fabricate.
> From a later message, the man had two ways. Cone
> “This is a huge box for those who used them to make some sheet seeds, fertilizers, and blankets, so they are so suitable. It was made of fermenting sugar and the winner adjacent their jars of fresh milk. They printed a print of such a tiny box among sugars filling the rocks.”
> - Glambela (2018 Nov 22)
> Fungi are popular science food crops covered with many

**126M craft**

> "This one was multi-dimensional, it turned out to be a real big hoot. We just started. We got over $40 million of equipment from orbiters, five partners nationally, more than anything."
> Yes, Obama bonfird the science expert
> Here's a sneaky bonus:
> - Japan has surpassed 100 "dots" in its newest plans to launch this space raft into space. Clearly, the matter is getting complicated as to how that would progress later. That must be as planned and countably simple (but absolutely very time- and time-intense) as possible.Animate big data? That picture doesn’t look pretty from outer space, but that it’s probably where your computers come in. Animate big data marks the immensity of the enterprise. That plenty of beautiful data can be packaged right into space, filling the space gaps and thinking your costs would be dollars short (read full article is here: 3). Many of all kinds of data and be the infant, finding out, or revealing inside from inside about Manag
