// NON'S Mini — первая тестовая разговорная модель
// Версия 0.1.0
// Отдельное расширение TurboWarp. Это стартовый прототип с простым распознаванием
// приветствий, а не нейросеть с обученными весами. Следующий этап — заменить
// таблицу намерений обучаемой моделью, сохранив интерфейс блоков.

(function (Scratch) {
  "use strict";

  if (!Scratch || !Scratch.extensions) {
    throw new Error("NON'S Mini требует API расширений TurboWarp");
  }

  class NonsMini {
    constructor() {
      this.lastReply = "";
      this.systemPrompt = "";
      this.lastInput = "";
      this.turns = 0;
    }

    getInfo() {
      return {
        id: "nonsmini",
        name: "NON'S Mini",
        color1: "#6956a5",
        color2: "#57458f",
        color3: "#443675",
        blocks: [
          {
            opcode: "reply",
            blockType: Scratch.BlockType.COMMAND,
            text: "ответить на [MESSAGE]",
            arguments: {
              MESSAGE: {
                type: Scratch.ArgumentType.STRING,
                defaultValue: "Привет"
              }
            }
          },
          {
            opcode: "getReply",
            blockType: Scratch.BlockType.REPORTER,
            text: "ответ NON'S Mini"
          },
          {
            opcode: "setPrompt",
            blockType: Scratch.BlockType.COMMAND,
            text: "системный промпт [PROMPT]",
            arguments: {
              PROMPT: {
                type: Scratch.ArgumentType.STRING,
                defaultValue: ""
              }
            }
          },
          {
            opcode: "getPrompt",
            blockType: Scratch.BlockType.REPORTER,
            text: "системный промпт NON'S Mini"
          },
          {
            opcode: "getTurns",
            blockType: Scratch.BlockType.REPORTER,
            text: "количество сообщений NON'S Mini"
          },
          {
            opcode: "reset",
            blockType: Scratch.BlockType.COMMAND,
            text: "сбросить NON'S Mini"
          }
        ]
      };
    }

    normalize(text) {
      return String(text || "")
        .toLocaleLowerCase("ru")
        .replace(/ё/g, "е")
        .replace(/[^a-zа-я0-9\s-]/giu, " ")
        .replace(/\s+/g, " ")
        .trim();
    }

    reply(args) {
      const original = String(args.MESSAGE || "").trim();
      const message = this.normalize(original);
      this.lastInput = original;
      this.turns += 1;

      if (!message) {
        this.lastReply = "Напиши мне что-нибудь 🙂";
        return;
      }

      // Приветствия — первая проверяемая способность прототипа.
      const greeting = /^(привет|приветик|здравствуй|здравствуйте|хай|хей|йо|ку|доброе утро|добрый день|добрый вечер)(\s|$)/i;
      if (greeting.test(message)) {
        this.lastReply = "Привет! Как у тебя дела?";
        return;
      }

      if (/^(как дела|как ты|как поживаешь)(\s|$)/i.test(message)) {
        this.lastReply = "У меня всё отлично, спасибо! А у тебя как дела?";
        return;
      }

      if (/^(пока|до свидания|увидимся|бай)(\s|$)/i.test(message)) {
        this.lastReply = "Пока! Буду ждать нашей следующей беседы.";
        return;
      }

      if (/^(спасибо|благодарю)(\s|$)/i.test(message)) {
        this.lastReply = "Пожалуйста! Рад помочь 😊";
        return;
      }

      if (message.includes("?")) {
        this.lastReply = "Хороший вопрос! Пока я только учусь отвечать. Научи меня этому примеру в следующей версии.";
        return;
      }

      this.lastReply = "Я тебя услышал! Пока я маленькая тестовая модель и только учусь поддерживать разговор.";
    }

    getReply() {
      return this.lastReply;
    }

    setPrompt(args) {
      this.systemPrompt = String(args.PROMPT || "");
    }

    getPrompt() {
      return this.systemPrompt;
    }

    getTurns() {
      return this.turns;
    }

    reset() {
      this.lastReply = "";
      this.lastInput = "";
      this.turns = 0;
    }
  }

  Scratch.extensions.register(new NonsMini());
})(Scratch);
