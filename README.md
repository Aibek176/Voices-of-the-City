# Voices of the City: анализ обращений
граждан
Обзорный отчёт по проекту 3, Machine Learning II (RK2). Здесь описано, что делает
система и как она работает. Экспериментальные результаты в отчёт не включены.
1. Проблема и цель
Городская горячая линия получает тысячи сообщений на разных языках, и
сотрудники не успевают читать все. Цель проекта: автоматически группировать
обращения по темам и направлять новое сообщение в подходящую группу
(маршрутизация).
Разметки нет, поэтому темы ищутся методами обучения без учителя. Главная
гипотеза для проверки: в многоязычных текстах кластеры отражают сначала
язык и только потом смысл.
2. Как работает система
Шаг
Что происходит
Текст
Эмбеддинг
На вход поступает сообщение на любом из языков набора данных.
Модель sentence embeddings превращает текст в вектор чисел.
Близкие по смыслу тексты должны получать близкие векторы.
Снижение размерности PCA или UMAP сжимают вектор перед кластеризацией.
Кластеризация
Похожие сообщения объединяются в группы, которые затем
описываются простыми словами.
Маршрутизация
Мониторинг
3. Данные
API возвращает кластер для нового сообщения.
Проверяется, не изменились ли входящие данные.
Используется публичный многоязычный набор отзывов или новостей. Он заменяет
настоящие обращения граждан, которые могут содержать персональные данные.
Поэтому выводы нельзя напрямую переносить на реальную горячую линию.
4. Поиск тем
Сравниваются минимум два метода кластеризации, например K-Means и
агломеративная, и два метода снижения размерности: PCA и UMAP. PCA линейный и
сохраняет направления наибольшего разброса. UMAP нелинейный и лучше
сохраняет локальное соседство, но расстояниям между далёкими группами на его
графике доверять нельзя.
Число кластеров выбирается минимум по трём критериям, например silhouette,
Davies–Bouldin и Calinski–Harabasz. Устойчивость проверяется на 20
бутстрэп-выборках с помощью Adjusted Rand Index: чем ближе он к 1, тем
стабильнее разбиение.
Отдельный тест с null-моделью применяет тот же алгоритм к данным без
настоящей структуры. Если метрики там похожи на метрики реальных данных,
красивые кластеры ничего не доказывают.
5. Генеративные модели
VAE учится сжимать эмбеддинг в скрытое пространство и восстанавливать его.
Интерполяция между двумя точками показывает, как плавно меняется смысл.
Параметр beta задаёт баланс между точностью восстановления и регулярностью
скрытого пространства.
GAN состоит из генератора и критика: один создаёт синтетические векторы,
другой отличает их от настоящих. Для каждого синтетического вектора можно
найти ближайшее реальное предложение и увидеть, что он примерно означает.
Качество проверяется количественной метрикой, тестом на mode collapse
(однообразие генерации), схемой train on synthetic, test on real и поиском слишком
близких копий реальных записей (проверка приватности).
6. Справедливость и риски
Нужно выяснить, группируются ли сообщения по языку вместо темы. Для этого
кластеры сравниваются отдельно с метками языка и темы. Затем измеряется
качество маршрутизации по языкам: если для одного языка ошибок больше,
обращения его носителей чаще попадают не туда.
Требуются минимум две метрики справедливости с 95% доверительными
интервалами, пересекающаяся подгруппа (например, язык и длина сообщения),
прокси-признак и один способ исправления. Возможный вариант: центрировать
эмбеддинги внутри каждого языка и посмотреть, как меняются справедливость и
точность.
7. Развёртывание
Сервис строится на FastAPI: /predict принимает сообщение и возвращает кластер,
/health показывает, что сервис работает. Pydantic проверяет входные данные,
Docker упаковывает приложение, GitHub Actions запускает проверку стиля, тесты и
сборку, а MLflow или DVC отслеживают эксперименты или версии.
Новый сленг или новая тема меняют распределение данных. Такой drift
отслеживается с помощью PSI и теста Колмогорова–Смирнова. При проблемах
выполняется откат на предыдущую версию модели.
8. Кейс: Microsoft Tay
В 2016 году Microsoft запустила в Twitter чат-бота Tay. Пользователи намеренно
подавали ему оскорбительные сообщения, бот начал воспроизводить подобный
контент, и меньше чем через сутки его отключили. Урок для проекта: данные от
пользователей нельзя использовать для обучения без фильтрации и контроля
человеком.
9. Ограничения и взгляд на 2030 год
Кластер не гарантирует, что найдена настоящая тема. Смешанные языки, сарказм
и очень короткие сообщения обрабатываются хуже. Срочные обращения не
должны зависеть только от автоматической маршрутизации.
К 2030 году такой проект, вероятно, мог бы использовать более сильные
многоязычные foundation models и компактные модели на локальных устройствах.
Одновременно будут важны объяснимость решений, соблюдение регулирования и
участие человека.



# Model Card: Voices of the City topic router

**Model.** Multilingual sentence embeddings + logistic regression, 7 topics.
**Intended use.** Suggest a queue for a hotline message in en, ru, kk, tr, de. A human decides.
**Out of scope.** Urgency or emergency detection, decisions about a person, other languages, mixed-language or slang-heavy text.
**Data.** SIB-200 (translated news/wiki sentences, 7 topics). It is NOT real citizen messages.

**Test accuracy:** 0.821 (95% bootstrap intervals below)

| Language | Accuracy [95% CI] |
|---|---|
| de | 0.853 [0.804, 0.902] |
| en | 0.858 [0.804, 0.907] |
| kk | 0.691 [0.632, 0.755] |
| ru | 0.848 [0.794, 0.897] |
| tr | 0.853 [0.804, 0.897] |

| Fairness gap (max - min over languages) | Value [95% CI] |
|---|---|
| accuracy_gap | 0.167 [0.113, 0.240] |
| equal_opportunity_gap | 0.591 [0.375, 0.786] |
| demographic_parity_gap | 0.069 [0.039, 0.113] |

**Mitigation.** Per-language mean centering; alpha chosen on dev = 0.0. The API needs `lang` to apply it.
**Limitations.** Translated text is cleaner than real messages; small test set (204 sentences per language); labels come from English and are copied to translations.
**Risks.** A misrouted health message is delayed. Keep a manual queue for low-confidence predictions (< 0.5).
**Monitoring.** PSI and KS on confidence and novelty, see README. Retrain or roll back on alert.




DRAFT - rewrite in your own words before submission (course rule: the text must be your own).

In 2030 I expect this router to look very different, although the problem will be the same: many messages, several languages, few staff.

Foundation models. A multilingual language model could read a message, assign a queue, summarise it and draft a reply in Kazakh or Russian. My project suggests a condition: it has to be evaluated per language before anyone trusts the average. A large model can still be weaker in the language with less training data, and fluent output hides errors better than a confidence score does.

Regulation. Rules already exist. Kazakhstan's Law "On Artificial Intelligence" has been in force since January 2026 and takes a risk-based approach with labelling duties for AI content. In the EU, the AI Act's obligations for Annex III high-risk systems are scheduled from 2 December 2027. A hotline router that affects access to public services may need to show documentation, logs and human oversight, so the Model Card and monitoring here are a small version of what will be routine work.

Edge AI. Compact encoders can already run on a CPU. By 2030 a city service could process sensitive messages on its own server, so text with names and addresses does not leave the institution. The price is that someone local has to update and monitor the model.

Explainability. "The model said health" is not enough for an operator. I would show the three most similar past messages and their queues. This is understandable and can be checked, although similarity is evidence and not a full explanation of the decision.

My project in 2030 is therefore less a smarter classifier than a system that knows when to hand a message to a person.


<img width="1591" height="1008" alt="image" src="https://github.com/user-attachments/assets/8cb229fc-7f62-46cb-8e9d-38b2bef1866d" />
