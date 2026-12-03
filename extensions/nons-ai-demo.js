// ScratchAiLearnAddition — AI Trainer v1.0.0
// Standalone TurboWarp extension. Tiny trainable next-token language model.
// Copyright (c) 2026. MIT license.

(function (Scratch) {
  "use strict";

  if (!Scratch || !Scratch.extensions) throw new Error("TurboWarp extension API is required");

  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const rand = (scale) => (Math.random() * 2 - 1) * scale;
  const softmax = (logits) => {
    let m = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
    const out = new Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      out[i] = Math.exp(clamp(logits[i] - m, -40, 40));
      sum += out[i];
    }
    if (!sum || !Number.isFinite(sum)) return out.fill(1 / out.length);
    for (let i = 0; i < out.length; i++) out[i] /= sum;
    return out;
  };

  // Keeps words, numbers and punctuation as separate tokens.
  // Lowercasing is deliberate for a compact first-version vocabulary.
  const tokenize = (text) => {
    const matches = String(text || "").toLocaleLowerCase("ru")
      .match(/<user>|<assistant>|[a-zа-яё0-9]+|[^\s\p{L}\p{N}]/giu);
    return matches || [];
  };

  class AITrainer {
    constructor() {
      this.rawTexts = [];
      this.rawDialogs = [];
      this.vocab = [];
      this.tokenToId = Object.create(null);
      this.examples = [];
      this.validationExamples = [];
      this.validationLoss = 0;
      this.model = null;
      this.loss = 0;
      this.trainLoss = 0;
      this.steps = 0;
      this.status = "Модель не создана";
      this.error = "";
      this.lastPrediction = "";
      this.lastGenerated = "";
      this.lastThinking = null;
      this.systemPrompt = "";
      this.lastSplitCount = 0;
      this.contextSize = 4;
      this.embeddingSize = 12;
      this.hiddenSize = 32;
      this.learningRate = 0.01;
      this.beta1 = 0.9;
      this.beta2 = 0.999;
      this.epsilon = 1e-8;
      this.maxVocab = 1200;
      this.maxExamples = 50000;
    }

    getInfo() {
      return {
        id: "scratchailearntrainer",
        name: "AI Trainer",
        color1: "#5267b8",
        color2: "#40549e",
        color3: "#31427f",
        blocks: [
          { opcode: "addText", blockType: Scratch.BlockType.COMMAND, text: "добавить текст для обучения [TEXT]", arguments: { TEXT: { type: Scratch.ArgumentType.STRING, defaultValue: "Привет! Это пример текста." } } },
          { opcode: "splitAndAdd", blockType: Scratch.BlockType.COMMAND, text: "разделить на предложения и добавить [TEXT]", arguments: { TEXT: { type: Scratch.ArgumentType.STRING, defaultValue: "Кошка спит. Собака гуляет! Солнце светит." } } },
          { opcode: "clearTexts", blockType: Scratch.BlockType.COMMAND, text: "очистить тексты обучения" },
          { opcode: "importCorpus", blockType: Scratch.BlockType.COMMAND, text: "импортировать корпус JSON [JSON]", arguments: { JSON: { type: Scratch.ArgumentType.STRING, defaultValue: "{}" } } },
          { opcode: "addDialogue", blockType: Scratch.BlockType.COMMAND, text: "добавить диалог пользователь [USER] ассистент [ASSISTANT]", arguments: { USER: { type: Scratch.ArgumentType.STRING, defaultValue: "Привет!" }, ASSISTANT: { type: Scratch.ArgumentType.STRING, defaultValue: "Привет! Как дела?" } } },
          { opcode: "importDialogs", blockType: Scratch.BlockType.COMMAND, text: "импортировать диалоги JSON [JSON]", arguments: { JSON: { type: Scratch.ArgumentType.STRING, defaultValue: "[{\"user\":\"Привет\",\"assistant\":\"Здравствуйте!\"}]" } } },
          { opcode: "seedDialogs", blockType: Scratch.BlockType.COMMAND, text: "создать встроенную базу диалогов [COUNT]", arguments: { COUNT: { type: Scratch.ArgumentType.NUMBER, defaultValue: 5000 } } },
          { opcode: "prepareDialogs", blockType: Scratch.BlockType.COMMAND, text: "подготовить диалоги контекст [CONTEXT]", arguments: { CONTEXT: { type: Scratch.ArgumentType.NUMBER, defaultValue: 12 } } },
          { opcode: "prepare", blockType: Scratch.BlockType.COMMAND, text: "подготовить данные контекст [CONTEXT]", arguments: { CONTEXT: { type: Scratch.ArgumentType.NUMBER, defaultValue: 4 } } },
          { opcode: "createModel", blockType: Scratch.BlockType.COMMAND, text: "создать модель embedding [EMBED] hidden [HIDDEN] в двух слоях", arguments: { EMBED: { type: Scratch.ArgumentType.NUMBER, defaultValue: 12 }, HIDDEN: { type: Scratch.ArgumentType.NUMBER, defaultValue: 32 } } },
          { opcode: "train", blockType: Scratch.BlockType.COMMAND, text: "обучить модель шагов [STEPS] скорость [LR]", arguments: { STEPS: { type: Scratch.ArgumentType.NUMBER, defaultValue: 100 }, LR: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.01 } } },
          { opcode: "predict", blockType: Scratch.BlockType.COMMAND, text: "предсказать следующий токен после [PROMPT]", arguments: { PROMPT: { type: Scratch.ArgumentType.STRING, defaultValue: "кот любит" } } },
          { opcode: "generate", blockType: Scratch.BlockType.COMMAND, text: "сгенерировать токенов [COUNT] после [PROMPT] температура [TEMP]", arguments: { COUNT: { type: Scratch.ArgumentType.NUMBER, defaultValue: 20 }, PROMPT: { type: Scratch.ArgumentType.STRING, defaultValue: "кот" }, TEMP: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.8 } } },
          { opcode: "setSystemPrompt", blockType: Scratch.BlockType.COMMAND, text: "задать системный промпт [PROMPT]", arguments: { PROMPT: { type: Scratch.ArgumentType.STRING, defaultValue: "" } } },
          { opcode: "clearSystemPrompt", blockType: Scratch.BlockType.COMMAND, text: "очистить системный промпт" },
          { opcode: "generateReply", blockType: Scratch.BlockType.COMMAND, text: "ответить токенов [COUNT] на [PROMPT] температура [TEMP]", arguments: { COUNT: { type: Scratch.ArgumentType.NUMBER, defaultValue: 20 }, PROMPT: { type: Scratch.ArgumentType.STRING, defaultValue: "Привет! Как дела?" }, TEMP: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.8 } } },
          { opcode: "loadBrainURL", blockType: Scratch.BlockType.COMMAND, text: "загрузить мозг по URL [URL]", arguments: { URL: { type: Scratch.ArgumentType.STRING, defaultValue: "https://raw.githubusercontent.com/NEzmorin/ScratchAiLearnAddition/main/Models/NonsBrainAi65Kparamtrov.json" } } },
          { opcode: "loadBrainFile", blockType: Scratch.BlockType.COMMAND, text: "загрузить мозг из JSON-файла" },
          { opcode: "thinkReply", blockType: Scratch.BlockType.COMMAND, text: "режим размышления на [PROMPT] токенов [COUNT] температура [TEMP] кандидатов [CANDIDATES]", arguments: { PROMPT: { type: Scratch.ArgumentType.STRING, defaultValue: "Привет! Как дела?" }, COUNT: { type: Scratch.ArgumentType.NUMBER, defaultValue: 60 }, TEMP: { type: Scratch.ArgumentType.NUMBER, defaultValue: 0.7 }, CANDIDATES: { type: Scratch.ArgumentType.NUMBER, defaultValue: 3 } } },
          { opcode: "prepareFineTune", blockType: Scratch.BlockType.COMMAND, text: "подготовить дообучение на добавленных диалогах" },
          { opcode: "getLastReply", blockType: Scratch.BlockType.REPORTER, text: "последний ответ Non's" },
          { opcode: "getThinkingInfo", blockType: Scratch.BlockType.REPORTER, text: "отчёт режима размышления JSON" },
          { opcode: "exportBrain", blockType: Scratch.BlockType.REPORTER, text: "экспорт мозга JSON" },
          { opcode: "loadBrain", blockType: Scratch.BlockType.COMMAND, text: "загрузить мозг JSON [JSON]", arguments: { JSON: { type: Scratch.ArgumentType.STRING, defaultValue: "{}" } } },
          { opcode: "downloadBrain", blockType: Scratch.BlockType.COMMAND, text: "скачать файл мозга" },
          { opcode: "reset", blockType: Scratch.BlockType.COMMAND, text: "сбросить модель" },
          "---",
          { opcode: "getLoss", blockType: Scratch.BlockType.REPORTER, text: "ошибка обучения" },
          { opcode: "getValidationLoss", blockType: Scratch.BlockType.REPORTER, text: "ошибка проверки (новые данные)" },
          { opcode: "getBatchLoss", blockType: Scratch.BlockType.REPORTER, text: "ошибка случайных примеров" },
          { opcode: "getVocabSize", blockType: Scratch.BlockType.REPORTER, text: "размер словаря" },
          { opcode: "getExampleCount", blockType: Scratch.BlockType.REPORTER, text: "количество примеров" },
          { opcode: "getLastSplitCount", blockType: Scratch.BlockType.REPORTER, text: "последнее количество добавленных предложений" },
          { opcode: "getSteps", blockType: Scratch.BlockType.REPORTER, text: "шаги обучения" },
          { opcode: "getStatus", blockType: Scratch.BlockType.REPORTER, text: "статус модели" },
          { opcode: "getError", blockType: Scratch.BlockType.REPORTER, text: "ошибка модели" },
          { opcode: "getPrediction", blockType: Scratch.BlockType.REPORTER, text: "последнее предсказание" },
          { opcode: "getGenerated", blockType: Scratch.BlockType.REPORTER, text: "последняя генерация" },
          { opcode: "getSystemPrompt", blockType: Scratch.BlockType.REPORTER, text: "текущий системный промпт" }
        ]
      };
    }

    setError(message) {
      this.error = String(message);
      this.status = "Ошибка";
    }

    addText(args) {
      const text = String(args.TEXT || "").slice(0, 20000);
      if (!text.trim()) return;
      if (this.rawTexts.join("\n").length + text.length > 500000) {
        this.setError("Общий размер текстов превышает 500 000 символов");
        return;
      }
      this.rawTexts.push(text);
      this.status = "Текст добавлен";
      this.error = "";
    }

    splitAndAdd(args) {
      const source = String(args.TEXT || "").trim();
      if (!source) {
        this.lastSplitCount = 0;
        this.status = "Текст пуст";
        return;
      }
      // Keep sentence-ending punctuation in each piece for the tokenizer.
      const sentences = source.match(/[^.!?]+(?:[.!?]+|$)/g) || [];
      const before = this.rawTexts.length;
      this.lastSplitCount = 0;
      for (const sentence of sentences) {
        const clean = sentence.trim();
        if (!clean) continue;
        const previousError = this.error;
        this.addText({ TEXT: clean });
        if (this.error && this.error !== previousError) break;
      }
      this.lastSplitCount = this.rawTexts.length - before;
      if (this.error) {
        this.status = "Добавлено предложений: " + this.lastSplitCount + ". " + this.error;
      } else {
        this.status = "Добавлено предложений: " + this.lastSplitCount;
      }
    }

    addDialogue(args) {
      const user = String(args.USER || "").trim().slice(0, 10000);
      const assistant = String(args.ASSISTANT || "").trim().slice(0, 10000);
      if (!user || !assistant) return this.setError("В диалоге нужны и сообщение пользователя, и ответ ассистента");
      if (this.rawDialogs.length >= 10000) return this.setError("Достигнут лимит в 10 000 диалогов");
      this.rawDialogs.push({ user, assistant });
      this.status = "Диалог добавлен";
      this.error = "";
    }

    importDialogs(args) {
      try {
        const data = JSON.parse(String(args.JSON || "[]"));
        const items = Array.isArray(data) ? data : (Array.isArray(data.dialogs) ? data.dialogs : null);
        if (!items) throw new Error("Ожидается массив диалогов или объект с полем dialogs");
        let added = 0;
        for (const item of items) {
          if (!item || typeof item !== "object") continue;
          const user = item.user ?? item.prompt ?? item.input;
          const assistant = item.assistant ?? item.response ?? item.output;
          if (typeof user !== "string" || typeof assistant !== "string" || !user.trim() || !assistant.trim()) continue;
          if (this.rawDialogs.length >= 10000) break;
          this.rawDialogs.push({ user: user.trim().slice(0, 10000), assistant: assistant.trim().slice(0, 10000) });
          added++;
        }
        if (!added) throw new Error("Не найдено ни одной пары user/assistant (поддерживаются prompt/response и input/output)");
        this.status = "Импортировано диалогов: " + added;
        this.error = "";
      } catch (e) {
        this.setError("Импорт диалогов: " + e.message);
      }
    }

    seedDialogs(args) {
      // Synthetic starter set: 50 curated seed pairs expanded with phrasing variants.
      // These are not 5,000 independent facts or human-written conversations.
      const cores = [
        ["Привет!", "Привет! Рад тебя видеть. Чем займёмся?"],
        ["Как дела?", "Всё хорошо, спасибо! А у тебя как?"],
        ["Как тебя зовут?", "Я небольшая языковая модель, которую можно обучать."],
        ["Что ты умеешь?", "Я могу отвечать на вопросы и продолжать текст в пределах того, чему меня научили."],
        ["Что такое алгоритм?", "Алгоритм — это последовательность понятных шагов для решения задачи."],
        ["Что такое переменная в программировании?", "Переменная — это именованное место, где программа хранит значение."],
        ["Что такое цикл?", "Цикл повторяет набор команд несколько раз, пока выполняется заданное условие."],
        ["Чем ошибка отличается от бага?", "Ошибка — общее название неправильной работы. Баг — дефект программы, из-за которого она работает не так, как задумано."],
        ["Как лучше учиться программированию?", "Выбери небольшую задачу, попробуй решить её сам, проверь результат и разбери ошибки. Регулярная практика очень полезна."],
        ["Помоги составить план на день.", "Запиши все дела, выбери три самых важных, оцени время на каждое и оставь запас на перерывы."],
        ["Я ничего не успеваю.", "Давай упростим задачу: выберем одно самое важное дело и разобьём его на маленькие шаги."],
        ["Мне грустно.", "Жаль, что тебе сейчас тяжело. Хочешь рассказать, что произошло? Я постараюсь выслушать."],
        ["Я злюсь.", "Понимаю. Иногда полезно ненадолго остановиться, спокойно подышать и разобраться, что именно тебя задело."],
        ["Я сделал большую работу!", "Круто! Поздравляю — заметный результат складывается из множества небольших усилий."],
        ["Как попросить помощи?", "Опиши, что ты пытаешься сделать, что уже пробовал и на каком шаге возникла проблема."],
        ["Как написать хорошее объяснение?", "Сформулируй главную мысль, объясни её простыми словами и добавь понятный пример."],
        ["Сократи длинный текст.", "Пришли текст, и я выделю главную мысль и самые важные детали."],
        ["Составь список задач.", "Пришли описание дел, а я превращу его в короткий список с отдельным пунктом для каждой задачи."],
        ["Помоги придумать название проекта.", "Расскажи, для чего проект и какое впечатление должно создавать название. Тогда я предложу варианты."],
        ["Придумай идею для игры.", "Можно сделать игру, в которой игрок исследует комнаты, собирает подсказки и постепенно открывает общую историю."],
        ["Расскажи короткую шутку.", "Почему программист путает Хэллоуин и Рождество? Потому что OCT 31 равно DEC 25."],
        ["Что делать, если задача слишком сложная?", "Раздели её на части. Найди самый маленький шаг, который можно выполнить прямо сейчас."],
        ["Как проверить ответ?", "Проверь исходные данные, повтори вычисление другим способом и оцени, выглядит ли результат разумно."],
        ["Что такое энергия?", "Энергия — физическая величина, которая описывает способность системы совершать работу или вызывать изменения."],
        ["Почему небо голубое?", "Молекулы воздуха сильнее рассеивают коротковолновый синий свет, поэтому он заметен нам со всех сторон неба."],
        ["Почему лёд плавает в воде?", "Лёд обычно менее плотный, чем жидкая вода, поэтому он держится на поверхности."],
        ["Сколько будет 7 умножить на 8?", "7 умножить на 8 равно 56."],
        ["Сколько будет 125 плюс 75?", "125 плюс 75 равно 200."],
        ["Назови столицу Франции.", "Столица Франции — Париж."],
        ["Назови столицу Японии.", "Столица Японии — Токио."],
        ["На каком языке говорят в Бразилии?", "Официальный язык Бразилии — португальский."],
        ["Какая планета ближе всего к Солнцу?", "Ближе всего к Солнцу находится Меркурий."],
        ["Сколько дней в обычном году?", "В обычном году 365 дней."],
        ["Что такое библиотека в программировании?", "Библиотека — набор готового кода, который можно использовать в своей программе."],
        ["Что такое искусственный интеллект?", "Это область технологий, в которой создают системы для задач, обычно требующих человеческих интеллектуальных способностей."],
        ["Модель ответила неправильно. Что делать?", "Проверь обучающие примеры, добавь корректные варианты ответа и протестируй модель на новых вопросах."],
        ["Почему модель повторяет слова?", "Возможно, ей не хватает разнообразных примеров или настройки генерации. Проверь данные, контекст и параметры повторов."],
        ["Как сделать ответ короче?", "Задай ограничение прямо в запросе, например: «Ответь двумя предложениями»."],
        ["Как объяснить тему новичку?", "Начни с простого определения, используй знакомую аналогию и только потом переходи к техническим деталям."],
        ["Помоги сравнить два варианта.", "Назови варианты и критерии сравнения. Я разберу плюсы, минусы и компромиссы каждого."],
        ["Как не забыть важное дело?", "Запиши его в список или календарь и поставь напоминание на конкретное время."],
        ["Что делать во время перерыва?", "Встань, немного пройдись, попей воды и дай глазам отдохнуть от экрана."],
        ["Как начать большой проект?", "Определи цель, сделай минимальную рабочую версию и постепенно добавляй функции."],
        ["Что такое открытый исходный код?", "Это программное обеспечение, исходный код которого доступен на условиях выбранной лицензии."],
        ["Зачем нужна лицензия проекта?", "Лицензия объясняет, что другим людям разрешено делать с кодом и на каких условиях."],
        ["Как сообщить разработчику об ошибке?", "Укажи шаги для повторения ошибки, ожидаемый и фактический результат, а также сведения о программе."],
        ["Я не понял ответ.", "Ничего страшного. Скажи, какая часть непонятна, и я попробую объяснить иначе."],
        ["Можешь признать, что не знаешь?", "Да. Если мне не хватает информации, правильнее сказать об этом, а не придумывать ответ."],
        ["Давай общаться проще.", "Без проблем. Буду писать проще, короче и без лишних технических слов."],
        ["Спасибо за помощь!", "Пожалуйста! Рад, что смог помочь."]
      ];
      const normalQ = [q => q, q => "Пожалуйста, " + q.charAt(0).toLocaleLowerCase("ru") + q.slice(1), q => "Можешь ответить: " + q, q => "У меня вопрос. " + q, q => "Объясни, пожалуйста: " + q];
      const casualQ = [q => "Слушай, " + q.charAt(0).toLocaleLowerCase("ru") + q.slice(1), q => "Йо, " + q.charAt(0).toLocaleLowerCase("ru") + q.slice(1), q => "Бро, " + q.charAt(0).toLocaleLowerCase("ru") + q.slice(1)];
      const normalA = [a => a, a => "Конечно. " + a, a => "Вот что могу сказать. " + a, a => "Давай разберёмся. " + a, a => "Короткий ответ: " + a];
      const casualA = [a => "Ага, давай. " + a, a => "Без паники. " + a, a => "Окей, бро. " + a];
      const count = clamp(Math.floor(Number(args.COUNT) || 5000), 1, 5000);
      this.rawDialogs = [];
      for (let i = 0; i < count; i++) {
        const core = cores[i % cores.length];
        const variant = Math.floor(i / cores.length);
        const casual = (i % 10) === 0;
        const qBank = casual ? casualQ : normalQ;
        const aBank = casual ? casualA : normalA;
        this.rawDialogs.push({
          user: qBank[variant % qBank.length](core[0]),
          assistant: aBank[Math.floor(variant / qBank.length) % aBank.length](core[1])
        });
      }
      this.status = "Создано " + count + " синтетических диалогов (примерно 90% нейтральных, 10% разговорных)";
      this.error = "";
    }

    prepareDialogs(args) {
      const ctx = clamp(Math.floor(Number(args.CONTEXT) || 12), 1, 12);
      if (!this.rawDialogs.length) return this.setError("Сначала добавьте или импортируйте диалоги");
      const conversations = [];
      const counts = new Map();
      for (const pair of this.rawDialogs) {
        const tokens = ["<user>", ...tokenize(pair.user), "<assistant>", ...tokenize(pair.assistant), "<eos>"];
        if (tokens.length <= 3) continue;
        conversations.push(tokens);
        for (const token of tokens) counts.set(token, (counts.get(token) || 0) + 1);
      }
      const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
      const vocab = ["<pad>", "<unk>", "<eos>"];
      for (const [token] of sorted) {
        if (!vocab.includes(token)) vocab.push(token);
        if (vocab.length >= this.maxVocab) break;
      }
      this.vocab = vocab;
      this.tokenToId = Object.create(null);
      vocab.forEach((token, index) => { this.tokenToId[token] = index; });
      this.contextSize = ctx;
      this.examples = [];
      for (const tokens of conversations) {
        const ids = tokens.map(token => this.tokenToId[token] === undefined ? 1 : this.tokenToId[token]);
        const assistantMarker = this.tokenToId["<assistant>"];
        const assistantStart = ids.lastIndexOf(assistantMarker) + 1;
        for (let i = assistantStart; i < ids.length && this.examples.length < this.maxExamples; i++) {
          const input = new Array(ctx).fill(0);
          for (let j = 0; j < ctx; j++) {
            const sourceIndex = i - ctx + j;
            input[j] = sourceIndex < 0 ? 0 : ids[sourceIndex];
          }
          this.examples.push({ input, target: ids[i] });
        }
        if (this.examples.length >= this.maxExamples) break;
      }
      if (!this.examples.length) return this.setError("Не удалось подготовить обучающие примеры");
      this.splitValidationSet();
      this.validationLoss = 0;
      this.model = null;
      this.steps = 0;
      this.loss = 0;
      this.trainLoss = 0;
      this.status = "Диалоги подготовлены: " + this.rawDialogs.length + " пар; обучение только на ответах ассистента";
      this.error = "";
    }

    clearTexts() {
      this.rawTexts = [];
      this.rawDialogs = [];
      this.examples = [];
      this.validationExamples = [];
      this.validationLoss = 0;
      this.vocab = [];
      this.tokenToId = Object.create(null);
      this.model = null;
      this.loss = 0;
      this.trainLoss = 0;
      this.validationLoss = 0;
      this.steps = 0;
      this.status = "Тексты очищены";
      this.error = "";
    }

    importCorpus(args) {
      try {
        const data = JSON.parse(String(args.JSON || "{}"));
        let texts = [];
        if (Array.isArray(data)) texts = data.filter(x => typeof x === "string");
        else if (Array.isArray(data.texts)) texts = data.texts.filter(x => typeof x === "string");
        else if (Array.isArray(data.sentences)) texts = data.sentences.filter(x => typeof x === "string");
        else if (typeof data.text === "string") texts = [data.text];
        else if (Array.isArray(data.tokens)) texts = [data.tokens.join(" ")];
        else throw new Error("Не найден массив texts/sentences или поле text/tokens");
        for (const t of texts) this.addText({ TEXT: t });
        this.status = "Корпус импортирован: " + texts.length + " текст(ов)";
        this.error = "";
      } catch (e) {
        this.setError("Импорт корпуса: " + e.message);
      }
    }

    prepare(args) {
      const ctx = clamp(Math.floor(Number(args.CONTEXT) || 4), 1, 12);
      if (!this.rawTexts.length) return this.setError("Сначала добавьте тексты");
      const tokenized = [];
      const counts = new Map();
      for (const text of this.rawTexts) {
        const tokens = tokenize(text);
        if (!tokens.length) continue;
        tokens.push("<eos>");
        tokenized.push(tokens);
        for (const token of tokens) counts.set(token, (counts.get(token) || 0) + 1);
      }
      const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
      const vocab = ["<pad>", "<unk>", "<eos>"];
      for (const [token] of sorted) {
        if (!vocab.includes(token)) vocab.push(token);
        if (vocab.length >= this.maxVocab) break;
      }
      this.vocab = vocab;
      this.tokenToId = Object.create(null);
      vocab.forEach((t, i) => { this.tokenToId[t] = i; });
      this.contextSize = ctx;
      this.examples = [];
      for (const tokens of tokenized) {
        const ids = tokens.map(t => this.tokenToId[t] === undefined ? 1 : this.tokenToId[t]);
        for (let i = 0; i < ids.length && this.examples.length < this.maxExamples; i++) {
          const input = new Array(ctx).fill(0);
          for (let j = 0; j < ctx; j++) {
            const sourceIndex = i - ctx + j;
            input[j] = sourceIndex < 0 ? 0 : ids[sourceIndex];
          }
          this.examples.push({ input, target: ids[i] });
        }
        if (this.examples.length >= this.maxExamples) break;
      }
      this.splitValidationSet();
      this.model = null;
      this.steps = 0;
      this.loss = 0;
      this.trainLoss = 0;
      this.validationLoss = 0;
      this.status = "Данные подготовлены";
      this.error = "";
    }

    createModel(args) {
      if (!this.vocab.length || !this.examples.length) return this.setError("Сначала подготовьте данные");
      const e = clamp(Math.floor(Number(args.EMBED) || 12), 4, 48);
      const h = clamp(Math.floor(Number(args.HIDDEN) || 32), 8, 128);
      const v = this.vocab.length;
      const inputSize = this.contextSize * e;
      const model = {
        version: 2, layerCount: 2, contextSize: this.contextSize, embeddingSize: e, hiddenSize: h, vocabSize: v,
        embeddings: Array.from({ length: v }, () => Array.from({ length: e }, () => rand(0.08))),
        W1: Array.from({ length: h }, () => Array.from({ length: inputSize }, () => rand(Math.sqrt(2 / inputSize)))),
        b1: new Array(h).fill(0),
        Wmid: Array.from({ length: h }, () => Array.from({ length: h }, () => rand(Math.sqrt(2 / h)))),
        bmid: new Array(h).fill(0),
        W2: Array.from({ length: v }, () => Array.from({ length: h }, () => rand(Math.sqrt(2 / h)))),
        b2: new Array(v).fill(0),
        m: {}, vAdam: {}, t: 0
      };
      for (const key of ["embeddings", "W1", "b1", "Wmid", "bmid", "W2", "b2"]) {
        model.m[key] = model[key].map(row => Array.isArray(row) ? row.map(() => 0) : 0);
        model.vAdam[key] = model[key].map(row => Array.isArray(row) ? row.map(() => 0) : 0);
      }
      this.embeddingSize = e;
      this.hiddenSize = h;
      this.model = model;
      this.steps = 0;
      this.loss = 0;
      this.trainLoss = 0;
      this.status = "Модель создана";
      this.error = "";
    }

    forward(input) {
      const m = this.model, e = m.embeddingSize, h = m.hiddenSize;
      const x = [];
      for (let p = 0; p < m.contextSize; p++) {
        const id = input[p] >= 0 && input[p] < m.vocabSize ? input[p] : 1;
        for (let k = 0; k < e; k++) x.push(m.embeddings[id][k]);
      }
      const hidden = new Array(h);
      for (let i = 0; i < h; i++) {
        let z = m.b1[i];
        for (let j = 0; j < x.length; j++) z += m.W1[i][j] * x[j];
        hidden[i] = Math.tanh(z);
      }
      let hidden2 = null;
      if (m.Wmid) {
        hidden2 = new Array(h);
        for (let i = 0; i < h; i++) {
          let z = m.bmid[i];
          for (let j = 0; j < h; j++) z += m.Wmid[i][j] * hidden[j];
          hidden2[i] = Math.tanh(z);
        }
      }
      const outputHidden = hidden2 || hidden;
      const logits = new Array(m.vocabSize);
      for (let i = 0; i < m.vocabSize; i++) {
        let z = m.b2[i];
        for (let j = 0; j < h; j++) z += m.W2[i][j] * outputHidden[j];
        logits[i] = z;
      }
      return { x, hidden, hidden2, outputHidden, probs: softmax(logits) };
    }

    trainOne(example, lr) {
      const m = this.model, e = m.embeddingSize, h = m.hiddenSize, v = m.vocabSize;
      const f = this.forward(example.input);
      const probs = f.probs;
      const loss = -Math.log(Math.max(1e-12, probs[example.target]));
      const dLogits = probs.slice();
      dLogits[example.target] -= 1;

      const outputHidden = f.outputHidden || f.hidden;
      const dW2 = Array.from({ length: v }, () => new Array(h).fill(0));
      const db2 = dLogits.slice();
      const dHidden = new Array(h).fill(0);
      for (let i = 0; i < v; i++) for (let j = 0; j < h; j++) {
        dW2[i][j] = dLogits[i] * outputHidden[j];
        dHidden[j] += m.W2[i][j] * dLogits[i];
      }

      let dWmid = null, dbmid = null, dHidden1 = dHidden;
      if (m.Wmid) {
        const dMidPre = dHidden.map((g, i) => g * (1 - f.hidden2[i] * f.hidden2[i]));
        dWmid = Array.from({ length: h }, () => new Array(h).fill(0));
        dbmid = dMidPre.slice();
        dHidden1 = new Array(h).fill(0);
        for (let i = 0; i < h; i++) for (let j = 0; j < h; j++) {
          dWmid[i][j] = dMidPre[i] * f.hidden[j];
          dHidden1[j] += m.Wmid[i][j] * dMidPre[i];
        }
      }

      const dPre = dHidden1.map((g, i) => g * (1 - f.hidden[i] * f.hidden[i]));
      const dW1 = Array.from({ length: h }, () => new Array(f.x.length).fill(0));
      const db1 = dPre.slice();
      const dX = new Array(f.x.length).fill(0);
      for (let i = 0; i < h; i++) for (let j = 0; j < f.x.length; j++) {
        dW1[i][j] = dPre[i] * f.x[j];
        dX[j] += m.W1[i][j] * dPre[i];
      }
      const dEmb = Array.from({ length: v }, () => new Array(e).fill(0));
      for (let p = 0; p < m.contextSize; p++) {
        const id = example.input[p] >= 0 && example.input[p] < v ? example.input[p] : 1;
        for (let k = 0; k < e; k++) dEmb[id][k] += dX[p * e + k];
      }

      const grads = { embeddings: dEmb, W1: dW1, b1: db1, ...(dWmid ? { Wmid: dWmid, bmid: dbmid } : {}), W2: dW2, b2: db2 };
      m.t++;
      const b1corr = 1 - Math.pow(this.beta1, m.t);
      const b2corr = 1 - Math.pow(this.beta2, m.t);
      for (const key of Object.keys(grads)) {
        const grad = grads[key], param = m[key], mom = m.m[key], vel = m.vAdam[key];
        for (let i = 0; i < grad.length; i++) {
          if (Array.isArray(grad[i])) {
            for (let j = 0; j < grad[i].length; j++) {
              const g = clamp(grad[i][j], -5, 5);
              mom[i][j] = this.beta1 * mom[i][j] + (1 - this.beta1) * g;
              vel[i][j] = this.beta2 * vel[i][j] + (1 - this.beta2) * g * g;
              param[i][j] -= lr * (mom[i][j] / b1corr) / (Math.sqrt(vel[i][j] / b2corr) + this.epsilon);
            }
          } else {
            const g = clamp(grad[i], -5, 5);
            mom[i] = this.beta1 * mom[i] + (1 - this.beta1) * g;
            vel[i] = this.beta2 * vel[i] + (1 - this.beta2) * g * g;
            param[i] -= lr * (mom[i] / b1corr) / (Math.sqrt(vel[i] / b2corr) + this.epsilon);
          }
        }
      }
      return loss;
    }

    // Deterministic loss over a fixed set of examples.
    evaluateLoss(source = this.examples) {
      if (!this.model || !source.length) return 0;
      const sampleCount = Math.min(source.length, 2000);
      let total = 0;
      for (let i = 0; i < sampleCount; i++) {
        const index = sampleCount === 1 ? 0 : Math.floor(i * (source.length - 1) / (sampleCount - 1));
        const example = source[index];
        const probs = this.forward(example.input).probs;
        total += -Math.log(Math.max(1e-12, probs[example.target]));
      }
      return total / sampleCount;
    }

    train(args) {
      if (!this.model) return this.setError("Сначала создайте модель");
      if (!this.examples.length) return this.setError("Сначала подготовьте примеры для обучения");
      const count = clamp(Math.floor(Number(args.STEPS) || 1), 1, 2000);
      const lr = clamp(Number(args.LR) || 0.01, 0.000001, 0.1);
      this.learningRate = lr;
      let total = 0;
      for (let i = 0; i < count; i++) {
        const ex = this.examples[Math.floor(Math.random() * this.examples.length)];
        total += this.trainOne(ex, lr);
        this.steps++;
      }
      this.trainLoss = total / count;
      this.loss = this.evaluateLoss(this.examples);
      this.validationLoss = this.evaluateLoss(this.validationExamples);
      this.status = "Обучение выполнено";
      this.error = "";
    }

    splitValidationSet() {
      // Hold out the final 10% of prepared examples. This is a first diagnostic
      // split; dialogue-level splitting is preferable for rigorous evaluation.
      this.validationExamples = [];
      if (this.examples.length < 10) return;
      const holdoutCount = Math.max(1, Math.floor(this.examples.length * 0.1));
      this.validationExamples = this.examples.splice(this.examples.length - holdoutCount, holdoutCount);
    }

    encodePrompt(prompt) {
      const tokens = tokenize(prompt);
      const ids = tokens.map(t => this.tokenToId[t] === undefined ? 1 : this.tokenToId[t]);
      const input = new Array(this.contextSize).fill(0);
      const start = Math.max(0, ids.length - this.contextSize);
      const tail = ids.slice(start);
      for (let i = 0; i < tail.length; i++) input[this.contextSize - tail.length + i] = tail[i];
      return input;
    }

    predict(args) {
      if (!this.model) return this.setError("Модель не создана или не загружена");
      const input = this.encodePrompt(args.PROMPT);
      const probs = this.forward(input).probs;
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      this.lastPrediction = this.vocab[best] || "";
      this.status = "Предсказание готово";
      this.error = "";
    }

    generate(args) {
      if (!this.model) return this.setError("Модель не создана или не загружена");
      const count = clamp(Math.floor(Number(args.COUNT) || 1), 1, 200);
      const temp = clamp(Number(args.TEMP) || 0.8, 0.05, 3);
      let text = String(args.PROMPT || "");
      let input = this.encodePrompt(text);
      const pieces = [];
      for (let n = 0; n < count; n++) {
        const f = this.forward(input);
        const logits = f.probs.map(p => Math.log(Math.max(p, 1e-12)) / temp);
        const p = softmax(logits);
        let r = Math.random(), id = p.length - 1;
        for (let i = 0; i < p.length; i++) { r -= p[i]; if (r <= 0) { id = i; break; } }
        if (id === 2) break; // EOS
        const token = this.vocab[id] || "";
        if (token && token !== "<pad>" && token !== "<unk>") pieces.push(token);
        input = input.slice(1).concat([id]);
      }
      const continuation = pieces.join(" ").replace(/\s+([.,!?;:])/g, "$1");
      this.lastGenerated = continuation ? (text ? text + " " : "") + continuation : text;
      this.status = "Генерация завершена";
      this.error = "";
    }

    setSystemPrompt(args) {
      this.systemPrompt = String(args.PROMPT || "").trim().slice(0, 4000);
      this.status = this.systemPrompt ? "Системный промпт установлен" : "Системный промпт пуст";
      this.error = "";
    }

    clearSystemPrompt() {
      this.systemPrompt = "";
      this.status = "Системный промпт очищен";
      this.error = "";
    }

    generateReply(args) {
      if (!this.model) return this.setError("Модель не создана или не загружена");
      const prompt = String(args.PROMPT || "").trim();
      if (!prompt) return this.setError("Введите сообщение пользователя");
      const count = clamp(Math.floor(Number(args.COUNT) || 1), 1, 200);
      const temp = clamp(Number(args.TEMP) || 0.8, 0.05, 3);
      const ctx = this.contextSize;

      // Reserve up to one third of the tiny context window for the tail of
      // the system prompt. The remaining positions hold the user message
      // and the rolling assistant continuation.
      const rawSystem = tokenize(this.systemPrompt);
      const knownSystem = rawSystem
        .filter(token => this.tokenToId[token] !== undefined)
        .slice(-Math.max(1, Math.floor(ctx / 3)));
      const systemIds = knownSystem.map(token => this.tokenToId[token]);
      const dynamicCapacity = Math.max(1, ctx - systemIds.length);
      const conversationTokens = ["<user>", ...tokenize(prompt), "<assistant>"];
      const conversationIds = conversationTokens.map(token =>
        this.tokenToId[token] === undefined ? 1 : this.tokenToId[token]
      );
      let dynamicIds = conversationIds.slice(-dynamicCapacity);
      const pieces = [];
      const eosId = this.tokenToId["<eos>"] === undefined ? 2 : this.tokenToId["<eos>"];

      for (let n = 0; n < count; n++) {
        const input = systemIds.concat(dynamicIds);
        while (input.length < ctx) input.unshift(0);
        const probs = this.forward(input.slice(-ctx)).probs;
        // Mask padding, unknown and role markers from visible assistant output.
        const blocked = new Set(["<pad>", "<unk>", "<user>", "<assistant>"]
          .map(token => this.tokenToId[token]).filter(id => id !== undefined));
        const recent = new Set(pieces.slice(-8).map(token => this.tokenToId[token]));
        const candidates = [];
        for (let i = 0; i < probs.length; i++) {
          if (blocked.has(i)) continue;
          let score = Math.log(Math.max(probs[i], 1e-12)) / temp;
          if (recent.has(i)) score = score < 0 ? score * 1.15 : score / 1.15;
          candidates.push({ id: i, score });
        }
        candidates.sort((a, b) => b.score - a.score);
        const top = candidates.slice(0, 20);
        let maxScore = -Infinity;
        for (const item of top) if (item.score > maxScore) maxScore = item.score;
        const weights = top.map(item => Math.exp(clamp(item.score - maxScore, -40, 40)));
        const totalWeight = weights.reduce((sum, value) => sum + value, 0);
        let random = Math.random() * totalWeight;
        let id = top.length ? top[top.length - 1].id : eosId;
        for (let i = 0; i < top.length; i++) {
          random -= weights[i];
          if (random <= 0) { id = top[i].id; break; }
        }
        if (id === eosId) break;
        const token = this.vocab[id] || "";
        if (token) pieces.push(token);
        dynamicIds = dynamicIds.concat([id]).slice(-dynamicCapacity);
      }

      this.lastGenerated = pieces.join(" ").replace(/\s+([.,!?;:])/g, "$1");
      this.status = "Ответ сгенерирован";
      this.error = "";
      if (this.systemPrompt && !knownSystem.length) {
        this.status = "Ответ сгенерирован; токены системного промпта отсутствуют в словаре модели";
      }
    }

    exportBrain() {
      if (!this.model) return "";
      return JSON.stringify({
        format: "ScratchAiLearnAddition.Brain",
        formatVersion: this.model.Wmid ? 2 : 1,
        vocab: this.vocab,
        contextSize: this.contextSize,
        model: this.model,
        training: { steps: this.steps, loss: this.loss, trainLoss: this.trainLoss, validationLoss: this.validationLoss, learningRate: this.learningRate },
        settings: { systemPrompt: this.systemPrompt }
      });
    }

    loadBrain(args) {
      try {
        const data = JSON.parse(String(args.JSON || "{}"));
        if (data.format !== "ScratchAiLearnAddition.Brain" || ![1, 2].includes(Number(data.formatVersion))) throw new Error("Неподдерживаемый формат мозга");
        if (Number(data.formatVersion) === 2 && (!data.model || data.model.layerCount !== 2 || !Array.isArray(data.model.Wmid) || !Array.isArray(data.model.bmid))) throw new Error("Некорректная структура второго скрытого слоя");
        if (!Array.isArray(data.vocab) || !data.model) throw new Error("В файле отсутствуют словарь или веса");
        const m = data.model;
        if (m.vocabSize !== data.vocab.length || !Array.isArray(m.embeddings) || !Array.isArray(m.W1) || !Array.isArray(m.W2)) throw new Error("Повреждённая структура весов");
        if (data.vocab.length > this.maxVocab || m.contextSize < 1 || m.contextSize > 12 || m.hiddenSize > 128 || m.embeddingSize > 48) throw new Error("Размер модели превышает лимиты этой версии");
        this.vocab = data.vocab.slice();
        this.tokenToId = Object.create(null);
        this.vocab.forEach((t, i) => { this.tokenToId[t] = i; });
        this.contextSize = m.contextSize;
        this.embeddingSize = m.embeddingSize;
        this.hiddenSize = m.hiddenSize;
        this.model = m;
        this.steps = data.training ? Number(data.training.steps) || 0 : 0;
        this.loss = data.training ? Number(data.training.loss) || 0 : 0;
        this.trainLoss = data.training ? Number(data.training.trainLoss) || 0 : 0;
        this.validationLoss = data.training ? Number(data.training.validationLoss) || 0 : 0;
        this.validationExamples = [];
        this.systemPrompt = data.settings && typeof data.settings.systemPrompt === "string" ? data.settings.systemPrompt : "";
        this.status = "Модель загружена";
        this.error = "";
      } catch (e) {
        this.setError("Загрузка модели: " + e.message);
      }
    }

    downloadBrain() {
      const json = this.exportBrain();
      if (!json) return this.setError("Сначала создайте или загрузите модель");
      try {
        const blob = new Blob([json], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "ai-model-brain.json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        this.status = "Файл модели подготовлен";
        this.error = "";
      } catch (e) {
        this.setError("Не удалось скачать файл: " + e.message);
      }
    }

    reset() {
      this.model = null;
      this.vocab = [];
      this.tokenToId = Object.create(null);
      this.examples = [];
      this.loss = 0;
      this.trainLoss = 0;
      this.validationLoss = 0;
      this.validationExamples = [];
      this.steps = 0;
      this.lastPrediction = "";
      this.lastGenerated = "";
      this.status = "Модель сброшена";
      this.error = "";
    }

    getLoss() { return this.loss; }
    getValidationLoss() { return this.validationLoss; }
    getBatchLoss() { return this.trainLoss; }
    getVocabSize() { return this.vocab.length; }
    getExampleCount() { return this.examples.length; }
    getLastSplitCount() { return this.lastSplitCount; }
    getSteps() { return this.steps; }

    async loadBrainURL(args) {
      try {
        const url = String(args.URL || "").trim();
        if (!url) throw new Error("URL модели пуст");
        const response = await fetch(url, { cache: "no-store" });
        if (!response.ok) throw new Error("HTTP " + response.status + " при загрузке файла модели");
        const json = await response.text();
        this.loadBrain({ JSON: json });
      } catch (e) {
        this.setError("Загрузка мозга по URL: " + (e && e.message ? e.message : e));
      }
    }


    async loadBrainFile() {
      try {
        if (typeof document === "undefined") throw new Error("Выбор файла недоступен в этой среде");
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".json,application/json";
        input.style.display = "none";
        const file = await new Promise(resolve => {
          input.onchange = () => resolve(input.files && input.files[0] ? input.files[0] : null);
          input.oncancel = () => resolve(null);
          document.body.appendChild(input);
          input.click();
        });
        if (input.parentNode) input.parentNode.removeChild(input);
        if (!file) {
          this.status = "Загрузка файла отменена";
          return;
        }
        const json = await file.text();
        this.loadBrain({ JSON: json });
      } catch (e) {
        this.setError("Загрузка JSON-файла: " + (e && e.message ? e.message : e));
      }
    }

    prepareFineTune() {
      if (!this.model || !this.vocab.length) return this.setError("Сначала загрузите или создайте модель");
      if (!this.rawDialogs.length) return this.setError("Сначала добавьте хотя бы один диалог");
      const marker = this.tokenToId["<assistant>"];
      if (marker === undefined) return this.setError("В словаре модели нет токена <assistant>");
      const ctx = this.contextSize;
      const examples = [];
      this.examples = [];
      this.validationExamples = [];
      for (const pair of this.rawDialogs) {
        const tokens = ["<user>", ...tokenize(pair.user), "<assistant>", ...tokenize(pair.assistant), "<eos>"];
        const ids = tokens.map(token => this.tokenToId[token] === undefined ? 1 : this.tokenToId[token]);
        const assistantStart = ids.lastIndexOf(marker) + 1;
        for (let i = assistantStart; i < ids.length && examples.length < this.maxExamples; i++) {
          if (ids[i] === 1) continue;
          const input = new Array(ctx).fill(0);
          for (let j = 0; j < ctx; j++) {
            const sourceIndex = i - ctx + j;
            input[j] = sourceIndex < 0 ? 0 : ids[sourceIndex];
          }
          examples.push({ input, target: ids[i] });
        }
        if (examples.length >= this.maxExamples) break;
      }
      if (!examples.length) return this.setError("Не удалось подготовить примеры: токены ответов отсутствуют в словаре");
      this.examples = examples;
      this.validationExamples = [];
      if (examples.length >= 10) {
        const holdout = Math.max(1, Math.floor(examples.length * 0.1));
        this.validationExamples = examples.splice(examples.length - holdout, holdout);
      }
      const pairs = this.rawDialogs.length;
      this.rawDialogs = [];
      this.status = "Дообучение подготовлено: " + pairs + " диалогов, " + this.examples.length + " примеров; исходные веса сохранены";
      this.error = "";
    }

    _thinkingContext(prompt, plan) {
      const m = this.model, ctx = m.contextSize;
      const sys = tokenize(this.systemPrompt)
        .filter(token => this.tokenToId[token] !== undefined)
        .slice(-Math.max(1, Math.floor(ctx / 3)))
        .map(token => this.tokenToId[token]);
      const dynCap = Math.max(1, ctx - sys.length);
      const planIds = tokenize(plan || "").map(token => this.tokenToId[token] === undefined ? 1 : this.tokenToId[token]);
      const planCap = Math.min(planIds.length, Math.max(0, Math.min(3, Math.floor(dynCap / 4))));
      const promptIds = tokenize(prompt).map(token => this.tokenToId[token] === undefined ? 1 : this.tokenToId[token]);
      const promptCap = Math.max(1, dynCap - planCap - 2);
      const dynamic = ["<user>", ...promptIds.slice(-promptCap), ...planIds.slice(-planCap), "<assistant>"]
        .map(token => this.tokenToId[token] === undefined ? 1 : this.tokenToId[token])
        .slice(-dynCap);
      return { sys, dynamic, dynCap, ctx };
    }

    _thinkingProbs(context) {
      const input = context.sys.concat(context.dynamic);
      while (input.length < context.ctx) input.unshift(0);
      return this.forward(input.slice(-context.ctx)).probs;
    }

    _thinkingGenerate(prompt, options = {}) {
      const temperature = clamp(Number(options.temperature) || 0.7, 0.05, 3);
      const topK = clamp(Math.floor(Number(options.topK) || 20), 1, 100);
      const maxTokens = clamp(Math.floor(Number(options.maxTokens) || 60), 1, 120);
      const context = this._thinkingContext(prompt, options.plan || "");
      const blocked = new Set(["<pad>", "<unk>", "<user>", "<assistant>"]
        .map(token => this.tokenToId[token]).filter(id => id !== undefined));
      const eos = this.tokenToId["<eos>"] === undefined ? 2 : this.tokenToId["<eos>"];
      const pieces = [], recent = [];
      for (let n = 0; n < maxTokens; n++) {
        const probs = this._thinkingProbs(context);
        const recentSet = new Set(recent.slice(-8));
        const scores = [];
        for (let id = 0; id < probs.length; id++) {
          if (blocked.has(id)) continue;
          let score = Math.log(Math.max(probs[id], 1e-12)) / temperature;
          if (recentSet.has(id)) score = score < 0 ? score * 1.15 : score / 1.15;
          scores.push({ id, score });
        }
        scores.sort((a, b) => b.score - a.score);
        const chosen = scores.slice(0, topK);
        if (!chosen.some(item => item.id === eos)) {
          const eosItem = scores.find(item => item.id === eos);
          if (eosItem) chosen.push(eosItem);
        }
        if (!chosen.length) break;
        const maxScore = chosen[0].score;
        const weights = chosen.map(item => Math.exp(clamp(item.score - maxScore, -40, 40)));
        const total = weights.reduce((sum, value) => sum + value, 0);
        let random = Math.random() * total;
        let pick = chosen[chosen.length - 1].id;
        for (let i = 0; i < chosen.length; i++) {
          random -= weights[i];
          if (random <= 0) { pick = chosen[i].id; break; }
        }
        if (pick === eos) break;
        const token = this.vocab[pick];
        if (token) pieces.push(token);
        recent.push(pick);
        context.dynamic = context.dynamic.concat([pick]).slice(-context.dynCap);
      }
      return pieces.join(" ").replace(/\\s+([.,!?;:])/g, "$1").trim();
    }

    _scoreThinkingContinuation(prompt, continuation, plan = "") {
      const tokens = tokenize(continuation);
      if (!tokens.length) return { score: -100, meanLogProb: -100, repeatRatio: 1, tokenCount: 0 };
      const context = this._thinkingContext(prompt, plan);
      let logSum = 0, count = 0;
      const ids = [];
      for (const token of tokens) {
        const id = this.tokenToId[token];
        if (id === undefined || id === 0 || id === 1) continue;
        const probs = this._thinkingProbs(context);
        logSum += Math.log(Math.max(probs[id], 1e-12));
        count++;
        ids.push(id);
        context.dynamic = context.dynamic.concat([id]).slice(-context.dynCap);
      }
      const words = continuation.toLocaleLowerCase("ru").match(/[\p{L}\p{N}]+/gu) || [];
      const seen = new Set(), bigrams = new Set();
      let repeatedTokens = 0, repeatedBigrams = 0;
      for (let i = 0; i < words.length; i++) {
        if (seen.has(words[i])) repeatedTokens++;
        seen.add(words[i]);
        if (i > 0) {
          const key = words[i - 1] + ":" + words[i];
          if (bigrams.has(key)) repeatedBigrams++;
          bigrams.add(key);
        }
      }
      const repeatRatio = words.length ? repeatedTokens / words.length : 1;
      const meanLogProb = count ? logSum / count : -100;
      const shortPenalty = Math.max(0, 3 - words.length) * 0.35;
      const longPenalty = Math.max(0, words.length - 16) * 0.025;
      const punctuationBonus = /[.!?]$/.test(continuation.trim()) ? 0.04 : 0;
      const score = meanLogProb - repeatRatio * 1.25 - repeatedBigrams * 0.45 - shortPenalty - longPenalty + punctuationBonus;
      return { score, meanLogProb, repeatRatio, tokenCount: count };
    }

    thinkReply(args) {
      if (!this.model) return this.setError("Модель не создана или не загружена");
      const prompt = String(args.PROMPT || "").trim();
      if (!prompt) return this.setError("Введите сообщение пользователя");
      const candidatesWanted = clamp(Math.floor(Number(args.CANDIDATES) || 3), 2, 5);
      const baseTemp = clamp(Number(args.TEMP) || 0.7, 0.05, 3);
      const conceptTokens = 12;
      const tempFactors = [0.82, 1, 1.18, 0.94, 1.3];
      const concepts = [];
      for (let i = 0; i < candidatesWanted; i++) {
        const text = this._thinkingGenerate(prompt, {
          maxTokens: conceptTokens,
          temperature: clamp(baseTemp * tempFactors[i], 0.05, 3),
          topK: 20,
          plan: ""
        });
        if (!text) continue;
        if (concepts.some(item => item.text.toLocaleLowerCase("ru") === text.toLocaleLowerCase("ru"))) continue;
        concepts.push({ text, ...this._scoreThinkingContinuation(prompt, text, "") });
      }
      if (!concepts.length) {
        this.generateReply({ PROMPT: prompt, COUNT: args.COUNT || 60, TEMP: baseTemp });
        this.lastThinking = { concepts: [], selectedConcept: "", finalScores: [], note: "Не удалось получить варианты; выполнен быстрый ответ." };
        return;
      }
      concepts.sort((a, b) => b.score - a.score);
      const selectedConcept = concepts[0].text;
      const finals = [];
      const finalCount = clamp(Math.floor(Number(args.COUNT) || 60), 12, 100);
      for (let i = 0; i < 2; i++) {
        const text = this._thinkingGenerate(prompt, {
          plan: selectedConcept,
          maxTokens: finalCount,
          temperature: clamp(baseTemp * (i === 0 ? 0.92 : 1.12), 0.05, 3),
          topK: 20
        });
        if (!text || finals.some(item => item.text.toLocaleLowerCase("ru") === text.toLocaleLowerCase("ru"))) continue;
        finals.push({ text, ...this._scoreThinkingContinuation(prompt, text, selectedConcept) });
      }
      finals.sort((a, b) => b.score - a.score);
      const chosen = finals[0] || { text: selectedConcept, score: concepts[0].score };
      this.lastGenerated = chosen.text;
      this.lastThinking = {
        selectedConcept,
        concepts: concepts.map(item => ({ text: item.text, score: item.score, meanLogProb: item.meanLogProb, repeatRatio: item.repeatRatio })),
        finalScores: finals.map(item => ({ score: item.score, meanLogProb: item.meanLogProb, repeatRatio: item.repeatRatio })),
        selectedFinal: 0,
        note: "Оценка основана на вероятности токенов и штрафах за повторы/длину. Это не проверка смысла или фактов."
      };
      this.status = "Ответ в режиме размышления сгенерирован";
      this.error = "";
    }

    getLastReply() { return this.lastGenerated || ""; }
    getThinkingInfo() { return this.lastThinking ? JSON.stringify(this.lastThinking) : "{}"; }

    getStatus() { return this.status; }
    getError() { return this.error; }
    getPrediction() { return this.lastPrediction; }
    getGenerated() { return this.lastGenerated; }
    getSystemPrompt() { return this.systemPrompt; }
  }

  Scratch.extensions.register(new AITrainer());
})(Scratch);
