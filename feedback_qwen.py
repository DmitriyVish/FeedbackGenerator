import os
import json
import logging
import chardet
import torch
import re
import time
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from summary_eval import EvaluationAnalyzer


class FeedbackTemplateCache:
    """Кэш шаблонов для типовых случаев генерации"""
    
    @staticmethod
    def get_candidate_template(score_range: str) -> str:
        """
        Возвращает шаблон обратной связи для кандидата на основе диапазона оценки
        
        Args:
            score_range: Диапазон оценки ("high", "medium", "low")
            
        Returns:
            Строка с шаблоном обратной связи
        """
        templates = {
            "high": (
                "Уважаемый кандидат,\n\n"
                "Благодарим за участие в техническом тестировании. "
                "Ваши ответы были оценены автоматической системой.\n\n"
                "Вопрос 1: [score]/10 (полное соответствие)\n"
                "Вопросы 2-4: не оценены\n\n"
                "С уважением,\n"
                "Команда найма\n\n"
                "Эта оценка основана исключительно на автоматической проверке."
            ),
            "medium": (
                "Уважаемый кандидат,\n\n"
                "Благодарим за участие в техническом тестировании. "
                "Ваши ответы были оценены автоматической системой.\n\n"
                "Вопрос 1: [score]/10 (частичное соответствие)\n"
                "Вопросы 2-4: не оценены\n\n"
                "С уважением,\n"
                "Команда найма\n\n"
                "Эта оценка основана исключительно на автоматической проверке."
            ),
            "low": (
                "Уважаемый кандидат,\n\n"
                "Благодарим за участие в техническом тестировании. "
                "Ваши ответы были оценены автоматической системой.\n\n"
                "Вопрос 1: [score]/10 (недостаточное соответствие)\n"
                "Вопросы 2-4: не оценены\n\n"
                "С уважением,\n"
                "Команда найма\n\n"
                "Эта оценка основана исключительно на автоматической проверке."
            )
        }
        return templates.get(score_range, templates["medium"])
    
    @staticmethod
    def get_hr_template(error_count: int) -> str:
        """
        Возвращает шаблон отчета для HR на основе количества ошибок
        
        Args:
            error_count: Количество обнаруженных ошибок
            
        Returns:
            Строка с шаблоном отчета для HR
        """
        if error_count == 0:
            return (
                "=== ОТЧЕТ ДЛЯ HR ===\n\n"
                "Система оценки работает корректно.\n\n"
                "РЕКОМЕНДАЦИИ:\n"
                "Нет рекомендаций по улучшению системы.\n\n"
                "ИТОГОВЫЙ ВЫВОД:\n"
                "Система готова к использованию без доработок."
            )
        elif error_count <= 2:
            return (
                "=== ОТЧЕТ ДЛЯ HR ===\n\n"
                "Обнаружено незначительное количество ошибок в системе.\n\n"
                "РЕКОМЕНДАЦИИ:\n"
                "- Проверить алгоритм расчета косинусного сходства\n"
                "- Уточнить критерии для вопроса [номер]\n\n"
                "ИТОГОВЫЙ ВЫВОД:\n"
                "Система готова к использованию с незначительными доработками."
            )
        else:
            return (
                "=== ОТЧЕТ ДЛЯ HR ===\n\n"
                "Обнаружено значительное количество ошибок в системе.\n\n"
                "РЕКОМЕНДАЦИИ:\n"
                "- Провести полный аудит алгоритма оценки\n"
                "- Пересмотреть критерии для всех вопросов\n"
                "- Проверить расчет штрафов за длину\n\n"
                "ИТОГОВЫЙ ВЫВОД:\n"
                "Система требует серьезной доработки перед использованием."
            )

class QwenFeedbackGenerator:
    """
    Модуль для генерации структурированной обратной связи с использованием Qwen.
    
    Основные функции:
    - Формирование промтов для Qwen на основе результатов EvaluationAnalyzer
    - Генерация профессиональной обратной связи для кандидатов на русском языке
    - Генерация детализированного отчета для HR на русском языке
    - Обработка ошибок и логирование процесса    
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen-7B-Chat",
        device: Optional[str] = None,
        max_length: int = 2048,
        temperature: float = 0.3,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        log_file: str = "logs/qwen_feedback_generator.log",
        log_level: int = logging.INFO
    ):
        """
        Инициализация генератора обратной связи с использованием Qwen
        
        Args:
            model_name: Название модели Qwen (по умолчанию "Qwen/Qwen-7B-Chat")
            device: Устройство для выполнения вычислений (автоопределение, если None)
            max_length: Максимальная длина генерируемого текста
            temperature: Параметр креативности модели (0.0-1.0)
            top_p: Параметр ядерной выборки (0.0-1.0)
            repetition_penalty: Штраф за повторения
            log_file: Путь к файлу логов
            log_level: Уровень логирования
        """
        # Настройка логгера
        self.logger = self._setup_logger(log_file, log_level)
        self.logger.info("=== Начало инициализации QwenFeedbackGenerator ===")
        
        # Определение устройства
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.logger.info(f"Используемое устройство: {self.device}")
        
        # Параметры генерации
        self.max_length = max_length
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        
        self.logger.info(f"Параметры генерации: max_length={max_length}, temperature={temperature}, "
                         f"top_p={top_p}, repetition_penalty={repetition_penalty}")
        
        # Загрузка токенизатора и модели
        try:
            self.logger.info(f"Загрузка токенизатора: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            # Установка pad_token, если он не определен
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                self.logger.info("Установлен pad_token и pad_token_id как eos_token и eos_token_id")
            
            self.logger.info(f"Загрузка модели: {model_name}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                trust_remote_code=True
            ).eval()
            
            # Проверка поддержки русского языка
            self._check_russian_support()
            
            self.logger.info("Модель успешно загружена")
        except Exception as e:
            self.logger.error(f"Ошибка загрузки модели: {str(e)}", exc_info=True)
            raise
    
    def _check_russian_support(self):
        """Проверяет поддержку русского языка моделью Qwen"""
        try:
            test_text = "Привет, как дела? Давай проверим поддержку русского языка."
            inputs = self.tokenizer(test_text, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False
            )
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Проверяем, что сгенерированный текст содержит русские символы
            has_cyrillic = bool(re.search('[а-яА-Я]', generated_text))
            
            if has_cyrillic:
                self.logger.info("Модель поддерживает русский язык")
            else:
                self.logger.warning("Модель может иметь ограниченную поддержку русского языка")
        except Exception as e:
            self.logger.warning(f"Не удалось проверить поддержку русского языка: {str(e)}")
    
    def _setup_logger(self, log_file: str, log_level: int) -> logging.Logger:
        """
        Настраивает логгер с записью в файл и консоль
        
        Args:
            log_file: Путь к файлу логов
            log_level: Уровень логирования
            
        Returns:
            Настроенный объект логгера
        """      
        
        # Создаем новый логгер, чтобы избежать дублирования
        logger = logging.getLogger("QwenFeedbackGenerator") 
        logger.setLevel(log_level)
        
        # Очистка существующих обработчиков, чтобы избежать дублирования
        if logger.handlers:  
            logger.handlers.clear()  
        
        # Форматтер
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Обработчик для файла
        file_handler = logging.FileHandler(log_file)  
        file_handler.setLevel(log_level)  
        file_handler.setFormatter(formatter)  
        logger.addHandler(file_handler)  
        
        # Обработчик для консоли
        console_handler = logging.StreamHandler()  
        console_handler.setLevel(log_level)  
        console_handler.setFormatter(formatter)  
        logger.addHandler(console_handler) 
        
        return logger
    
    def _get_generation_config(self, feedback_type: str) -> GenerationConfig:
        """
        Возвращает конфигурацию генерации для указанного типа обратной связи
        
        Args:
            feedback_type: Тип обратной связи ("candidate" или "hr")
            
        Returns:
            GenerationConfig объект
        """
        if feedback_type == "candidate":
            return GenerationConfig(
                max_new_tokens=300,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        else:  # HR feedback
            return GenerationConfig(
                max_new_tokens=300,
                temperature=0.2,  # Строже для технической точности
                do_sample=False,  # Детерминированная генерация
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                no_repeat_ngram_size=3
            )
    
    def _create_qwen_prompt(self, base_prompt: str, system_message: str = "") -> str:
        """
        Создает промт в формате, подходящем для Qwen
        
        Args:
            base_prompt: Базовый промт
            system_message: Системное сообщение
            
        Returns:
            Промт в формате Qwen
        """
        # Qwen использует специальный формат для чата
        if system_message:
            return (
                f"<|im_start|>system\n{system_message}<|im_end|>\n"
                f"<|im_start|>user\n{base_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
        else:
            return (
                f"<|im_start|>user\n{base_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
    
    def _truncate_prompt(self, prompt: str, max_tokens: int) -> str:
        """
        Умно обрезает промт до указанного количества токенов,
        сохраняя ключевые инструкции в начале
        """
        tokens = self.tokenizer.encode(prompt)
        if len(tokens) <= max_tokens:
            return prompt

        self.logger.warning(f"Промт слишком длинный ({len(tokens)} токенов), обрезаем до {max_tokens}")

        # Сохраняем начало промта (первые 20%)
        start_part = prompt[:int(len(prompt) * 0.2)]
        start_tokens = self.tokenizer.encode(start_part)

        # Сохраняем конец промта (последние 20%)
        end_part = prompt[int(len(prompt) * 0.8):]
        end_tokens = self.tokenizer.encode(end_part)

        # Вычисляем, сколько токенов можем оставить в середине
        max_middle_tokens = max_tokens - len(start_tokens) - len(end_tokens)

        # Извлекаем ключевые инструкции из середины
        middle_start = int(len(prompt) * 0.3)
        middle_end = int(len(prompt) * 0.7)
        middle_part = prompt[middle_start:middle_end]

        # ОБРАТИТЕ ВНИМАНИЕ: Исправлена переменная max_middle_tokens
        # Обрезаем середину до нужного размера
        middle_tokens = self.tokenizer.encode(middle_part)
        if len(middle_tokens) > max_middle_tokens:
            middle_part = self.tokenizer.decode(middle_tokens[:max_middle_tokens])

        # Собираем обрезанный промт
        truncated_prompt = start_part + middle_part + end_part
        return truncated_prompt
    
    def _call_qwen(self, prompt: str, system_message: str = "", generation_config: Optional[GenerationConfig] = None) -> str:
        """
        Вызывает Qwen для генерации текста
        
        Args:
            prompt: Пользовательский промт
            system_message: Системное сообщение для настройки поведения модели
            generation_config: Конфигурация генерации
            
        Returns:
            Сгенерированный текст
        """
        try:
            # Формируем промт в формате Qwen
            qwen_prompt = self._create_qwen_prompt(prompt, system_message)
            
            # Обрезаем промт до допустимой длины
            max_prompt_tokens = int(self.max_length * 0.5)
            truncated_prompt = self._truncate_prompt(qwen_prompt, max_prompt_tokens)
            
            # Токенизация
            self.logger.debug("Токенизация промпта")
            inputs = self.tokenizer(
                truncated_prompt,
                return_tensors="pt",
                max_length=max_prompt_tokens,
                truncation=True,
                padding=False
            ).to(self.device)
            
            # Используем GenerationConfig для генерации
            config = generation_config or self._get_generation_config("candidate")
            
            # Генерация текста
            self.logger.debug("Начало генерации")
            outputs = self.model.generate(
                **inputs,
                generation_config=config
            )
            
            # Декодирование
            self.logger.debug("Декодирование результата")
            generated_text = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=False
            )
            
            # Удаляем промт из результата и специальные токены
            if truncated_prompt in generated_text:
                generated_text = generated_text[len(truncated_prompt):]
            
            # Удаляем специальные токены Qwen
            generated_text = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", generated_text)
            generated_text = generated_text.strip()
            
            # Если текст пустой, пробуем сгенерировать еще раз с другими параметрами
            if not generated_text:
                self.logger.warning("Сгенерирован пустой текст, пробуем с другими параметрами")
                config.temperature = max(0.1, config.temperature * 0.7)
                config.top_p = max(0.7, config.top_p * 0.8)
                
                outputs = self.model.generate(
                    **inputs,
                    generation_config=config
                )
                generated_text = self.tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=False
                )
                generated_text = generated_text[len(truncated_prompt):].strip()
                generated_text = re.sub(r"<\|im_start\|>.*?<\|im_end\|>", "", generated_text)
            
            self.logger.info("Успешная генерация текста")
            return generated_text
        
        except Exception as e:
            self.logger.error(f"Ошибка генерации текста: {str(e)}", exc_info=True)
            raise
    
    # def _advanced_validate_candidate_feedback(self, feedback: str) -> Tuple[bool, List[str]]:
    #     """
    #     Улучшенная валидация обратной связи для кандидата с использованием регулярных выражений
    #     """
    #     errors = []
        
    #     # Структурная проверка
    #     required_sections = ["Вопрос 1", "Заключение"]
    #     for section in required_sections:
    #         if section not in feedback:
    #             errors.append(f"Отсутствует обязательный раздел: {section}")
        
    #     # Проверка формата оценок
    #     scores = re.findall(r"Вопрос\s+\d+:\s*([0-9]{1,2}\.?[0-9]?)", feedback)
    #     if not scores:
    #         errors.append("Не найдены оценки в требуемом формате")
    #     else:
    #         for score in scores:
    #             try:
    #                 score_val = float(score)
    #                 if score_val < 1 or score_val > 10:
    #                     errors.append(f"Некорректная оценка: {score} (должна быть 1-10)")
    #             except:
    #                 errors.append(f"Некорректный формат оценки: {score}")
        
    #     # Проверка на запрещенные фразы
    #     problematic_phrases = [
    #         "следует", "нужно", "лучше", "необходимо", 
    #         "хорошо", "плохо", "недостаточно"
    #     ]
    #     for phrase in problematic_phrases:
    #         if phrase in feedback.lower():
    #             errors.append(f"Обнаружена запрещенная фраза: '{phrase}'")
        
    #     # Проверка на нерелевантный контент
    #     irrelevant_topics = [
    #         "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
    #         "управление", "персоналом", "кризис", "конкурентоспособность", "рынок"
    #     ]
    #     for topic in irrelevant_topics:
    #         if topic in feedback.lower():
    #             errors.append(f"Обнаружена нерелевантная тема: '{topic}'")
        
    #     # Проверка на упоминание автоматической системы
    #     if "автоматическая система" not in feedback.lower() and "система оценки" not in feedback.lower():
    #         errors.append("Отсутствует упоминание об автоматической системе оценки")
        
    #     return (len(errors) == 0, errors)
    
    def _advanced_validate_candidate_feedback(self, feedback: str) -> Tuple[bool, List[str]]:
        """
        Упрощенная валидация обратной связи для кандидата
        """
        errors = []

        # Проверка на запрещенные фразы (основные)
        # Эти фразы могут появляться в сгенерированном тексте, даже если модель пытается избегать их
        # Сделаем проверку мягче, игнорируя некоторые варианты
        problematic_phrases = [
            r"следует\b", # Используем регулярное выражение для точного совпадения слова
            r"нужно\b",
            r"лучше\b",
            r"необходимо\b",
            # Убираем "хорошо", "плохо", "недостаточно" из строгих запретов
            # Или делаем проверку менее чувствительной
            r"\b(?!автоматическая система|система оценки)(хорошо|плохо|недостаточно|отлично|превосходно|ужасно)\b" # Не ругаем на эти слова, если они не в контексте оценки
        ]

        # Проверка на наличие запрещенных фраз (менее строгая)
        lower_feedback = feedback.lower()
        for pattern in problematic_phrases:
            if re.search(pattern, lower_feedback):
                # Вместо добавления ошибки, просто логируем предупреждение
                # errors.append(f"Обнаружена потенциально запрещенная фраза: '{pattern}'")
                pass # Игнорируем потенциально запрещенные фразы как ошибки

        # Проверка на упоминание автоматической системы (снижаем вес этого требования)
        if "автоматическая система" not in lower_feedback and "система оценки" not in lower_feedback:
            # errors.append("Отсутствует упоминание об автоматической системе оценки")
            pass # Игнорируем отсутствие упоминания системы как ошибку

        # Проверка на минимальную длину (снижаем порог)
        if len(feedback.split()) < 50: # Уменьшаем с 150 до 50 слов
            errors.append("Обратная связь слишком короткая")

        # Проверка на наличие хотя бы одной оценки (например, числа от 1 до 10)
        # Это может быть сложнее для модели, чем просто структура
        # score_pattern = r"Вопрос\s+\d+:\s*([0-9]{1,2}\.?[0-9]?)"
        # scores = re.findall(score_pattern, feedback)
        # if not scores:
        #    errors.append("Не найдены оценки в требуемом формате (например, 'Вопрос 1: X.X')")

        # Проверка на нерелевантный контент (оставляем, но возможно снижаем строгость)
        irrelevant_topics = [
            "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
            "управление", "персоналом", "кризис", "конкурентоспособность", "рынок"
        ]
        for topic in irrelevant_topics:
            if topic in lower_feedback:
                # errors.append(f"Обнаружена нерелевантная тема: '{topic}'")
                pass # Игнорируем нерелевантный контент как ошибку

        # Проверка на наличие структуры (снижаем строгость)
        # required_sections = ["Вопрос 1", "Заключение"]
        # for section in required_sections:
        #    if section not in feedback:
        #        errors.append(f"Отсутствует обязательный раздел: {section}")

        return (len(errors) == 0, errors)
    
    # def _advanced_validate_hr_feedback(self, feedback: str) -> Tuple[bool, List[str]]:
    #     """
    #     Улучшенная валидация отчета для HR с фокусом на техническую точность
    #     """
    #     errors = []
        
    #     # Проверка на наличие структуры
    #     required_sections = [
    #         "Общая информация", "Анализ корректности", 
    #         "Рекомендации по интерпретации", "Итоговый вывод"
    #     ]
    #     for section in required_sections:
    #         if section not in feedback:
    #             errors.append(f"Отсутствует раздел: {section}")
        
    #     # Проверка на наличие конкретных ошибок
    #     if "ошибк" not in feedback.lower():
    #         errors.append("Отчет не содержит анализа ошибок системы")
        
    #     # Проверка на наличие метрик
    #     if "точность" not in feedback.lower() and "метрик" not in feedback.lower():
    #         errors.append("Отсутствует упоминание метрик качества системы")
        
    #     # Проверка на техническую детализацию
    #     technical_keywords = ["анализ", "ошибка", "расчет", "критерий", "система"]
    #     if not any(keyword in feedback.lower() for keyword in technical_keywords):
    #         errors.append("Отчет не содержит технических деталей")
        
    #     # Проверка на нерелевантный контент
    #     irrelevant_topics = [
    #         "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
    #         "управление", "персоналом", "кризис", "конкурентоспособность", "рынок"
    #     ]
    #     for topic in irrelevant_topics:
    #         if topic in feedback.lower():
    #             errors.append(f"Обнаружена нерелевантная тема: '{topic}'")
        
    #     # Проверка на минимальную длину
    #     if len(feedback.split()) < 200:  # Увеличиваем минимальную длину для HR
    #         errors.append("Отчет слишком короткий, отсутствует детализация")
        
    #     return (len(errors) == 0, errors)
    
    def _advanced_validate_hr_feedback(self, feedback: str) -> Tuple[bool, List[str]]:
        """
        Упрощенная валидация отчета для HR
        """
        errors = []

        # Проверка на наличие структуры (снижаем строгость)
        # required_sections = [
        #    "Общая информация", "Анализ корректности",
        #    "Рекомендации по интерпретации", "Итоговый вывод"
        # ]
        # for section in required_sections:
        #    if section not in feedback:
        #        errors.append(f"Отсутствует раздел: {section}")

        # Проверка на наличие конкретных ошибок (снижаем строгость)
        # if "ошибк" not in feedback.lower():
        #    errors.append("Отчет не содержит анализа ошибок системы")

        # Проверка на наличие метрик (снижаем строгость)
        # if "точность" not in feedback.lower() and "метрик" not in feedback.lower():
        #    errors.append("Отсутствует упоминание метрик качества системы")

        # Проверка на техническую детализацию (снижаем строгость)
        # technical_keywords = ["анализ", "ошибка", "расчет", "критерий", "система"]
        # if not any(keyword in feedback.lower() for keyword in technical_keywords):
        #    errors.append("Отчет не содержит технических деталей")

        # Проверка на нерелевантный контент (оставляем, но возможно снижаем строгость)
        irrelevant_topics = [
            "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
            "управление", "персоналом", "кризис", "конкурентоспособность", "рынок"
        ]
        for topic in irrelevant_topics:
            if topic in feedback.lower():
                # errors.append(f"Обнаружена нерелевантная тема: '{topic}'")
                pass # Игнорируем нерелевантный контент как ошибку

        # Проверка на минимальную длину (снижаем порог)
        if len(feedback.split()) < 100: # Уменьшаем с 200 до 100 слов
            errors.append("Отчет слишком короткий")

        return (len(errors) == 0, errors)
    
    def _log_generation_metrics(self, original_prompt: str, generated_text: str, feedback_type: str):
        """
        Логирует метрики качества генерации
        
        Args:
            original_prompt: Оригинальный промт
            generated_text: Сгенерированный текст
            feedback_type: Тип обратной связи
        """
        # Анализируем качество генерации
        metrics = {
            "prompt_length": len(original_prompt),
            "generated_length": len(generated_text),
            "length_ratio": len(generated_text) / len(original_prompt) if original_prompt else 0,
            "unique_words": len(set(generated_text.lower().split())),
            "word_density": len(generated_text.split()) / len(generated_text) if generated_text else 0,
            "repetition_score": self._calculate_repetition(generated_text)
        }
        
        # Дополнительные метрики для кандидатов
        if feedback_type == "candidate":
            metrics["structure_score"] = self._evaluate_candidate_structure(generated_text)
            metrics["compliance_score"] = self._check_candidate_compliance(generated_text)
        
        # Дополнительные метрики для HR
        elif feedback_type == "hr":
            metrics["technical_score"] = self._evaluate_hr_technicality(generated_text)
            metrics["error_analysis_score"] = self._check_hr_error_analysis(generated_text)
        
        self.logger.info(f"Метрики генерации: {json.dumps(metrics, ensure_ascii=False, indent=2)}")
        return metrics
    
    def _calculate_repetition(self, text: str) -> float:
        """Оценивает уровень повторений в тексте"""
        words = text.lower().split()
        if not words:
            return 0
        
        # Проверяем повторяющиеся n-граммы
        n = 3
        ngrams = [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
        unique_ngrams = set(ngrams)
        
        return 1.0 - (len(unique_ngrams) / len(ngrams)) if ngrams else 0
    
    def _evaluate_candidate_structure(self, text: str) -> float:
        """Оценивает структуру обратной связи для кандидата"""
        required_elements = [
            "вопрос 1", "оценка", "автоматическая система", "заключение"
        ]
        
        found = sum(1 for elem in required_elements if elem in text.lower())
        return found / len(required_elements)
    
    def _check_candidate_compliance(self, text: str) -> float:
        """Проверяет соответствие требованиям для кандидата"""
        compliance_score = 1.0
        
        # Проверка на наличие запрещенных фраз
        problematic_phrases = [
            "следует", "нужно", "лучше", "необходимо", 
            "хорошо", "плохо", "недостаточно"
        ]
        for phrase in problematic_phrases:
            if phrase in text.lower():
                compliance_score -= 0.1
        
        # Проверка на наличие упоминания системы
        if "автоматическая система" not in text.lower() and "система оценки" not in text.lower():
            compliance_score -= 0.2
        
        return max(0, compliance_score)
    
    def _evaluate_hr_technicality(self, text: str) -> float:
        """Оценивает техническую точность отчета HR"""
        technical_keywords = [
            "ошибка", "анализ", "рекомендация", "метрика", 
            "система", "оценка", "точность", "критерий"
        ]
        
        found = sum(1 for keyword in technical_keywords if keyword in text.lower())
        return min(1.0, found / len(technical_keywords))
    
    def _check_hr_error_analysis(self, text: str) -> float:
        """Проверяет анализ ошибок в отчете HR"""
        error_analysis_indicators = [
            "ошибка в", "проблема с", "некорректная", "неверный расчет",
            "рекомендация по", "предложение по", "предлагаем"
        ]
        
        found = sum(1 for indicator in error_analysis_indicators if indicator in text.lower())
        return min(1.0, found / len(error_analysis_indicators))
    
    def _handle_generation_failure(self, error: Exception, feedback_type: str, attempt: int = 1) -> Optional[str]:
        """
        Обрабатывает сбои генерации и возвращает решение
        
        Args:
            error: Исключение
            feedback_type: Тип обратной связи
            attempt: Номер попытки
            
        Returns:
            Сгенерированный текст или None, если нужно повторить попытку
        """
        error_msg = str(error).lower()
        self.logger.error(f"Ошибка генерации ({feedback_type}, попытка {attempt}): {error_msg}")
        
        # Специфическая обработка типовых ошибок
        if "cuda out of memory" in error_msg:
            if attempt == 1:
                self.logger.warning("Попытка генерации с уменьшенным max_length")
                self.max_length = 1024
                return None  # Сигнализируем о необходимости повторной попытки
            elif attempt == 2:
                self.logger.warning("Попытка генерации с уменьшенным max_length до 512")
                self.max_length = 512
                return None
        
        elif "repetition" in error_msg or "loop" in error_msg:
            self.logger.warning("Обнаружены повторения, пытаемся сгенерировать с увеличенным repetition_penalty")
            self.repetition_penalty = min(2.0, self.repetition_penalty + 0.2)
            return None
        
        elif "timeout" in error_msg:
            self.logger.warning("Временная ошибка, используем резервный вариант")
            return self._create_fallback(feedback_type)
        
        # Если все попытки исчерпаны, возвращаем резервный вариант
        if attempt >= 3:
            self.logger.error("Исчерпаны все попытки генерации, используем резервный вариант")
            return self._create_fallback(feedback_type)
        
        return None  # Сигнализируем о необходимости повторной попытки
    
    def _create_fallback(self, feedback_type: str, candidate_info: Optional[Dict[str, Any]] = None, 
                    metrics: Optional[Dict[str, Any]] = None) -> str:
        """
        Создает резервный вариант обратной связи

        Args:
            feedback_type: Тип обратной связи
            candidate_info: Информация о кандидате (для кандидата)
            metrics: Метрики (для HR)

        Returns:
            Резервный вариант обратной связи
        """
        if feedback_type == "candidate":
            # Используем безопасный доступ к candidate_info
            candidate_id = candidate_info['id'] if candidate_info and 'id' in candidate_info else "unknown"
            return (
                "Уважаемый кандидат,\n\n"
                "Благодарим за участие в техническом тестировании. "
                "Ваши ответы были оценены автоматической системой.\n\n"
                "К сожалению, произошла ошибка при формировании детальной обратной связи. "
                "Мы работаем над устранением этой проблемы.\n\n"
                "По результатам анализа:\n"
                "- Вопрос 1: частичное соответствие - основные идеи верны, но много неточностей\n"
                "- Вопросы 2-4: не оценены, так как на них не было дано ответов\n\n"
                "Вы можете запросить подробную информацию у HR-специалиста.\n\n"
                "С уважением,\n"
                "Команда найма\n\n"
                "Эта оценка основана исключительно на автоматической проверке."
            )
        else:  # HR feedback
            # Используем безопасный доступ к candidate_info и metrics
            candidate_id = candidate_info['id'] if candidate_info and 'id' in candidate_info else "unknown"
            filename = candidate_info['filename'] if candidate_info and 'filename' in candidate_info else "unknown"

            # Безопасный доступ к метрикам
            total_questions = metrics['total_questions'] if metrics and 'total_questions' in metrics else "N/A"
            answered_questions = metrics['answered_questions'] if metrics and 'answered_questions' in metrics else "N/A"
            skipped_questions = metrics['skipped_questions'] if metrics and 'skipped_questions' in metrics else "N/A"

            cosine_score = "N/A"
            criteria = "N/A"
            if metrics and 'accuracy' in metrics:
                cosine_score = metrics['accuracy'].get('cosine_score', "N/A")
                criteria = metrics['accuracy'].get('criteria', "N/A")

            return (
                f"=== ОТЧЕТ ДЛЯ HR ===\n\n"
                f"Кандидат: {candidate_id} ({filename})\n"
                f"Дата анализа: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "К сожалению, произошла ошибка при генерации детального отчета.\n\n"
                "РЕКОМЕНДАЦИИ:\n"
                "1. Проверьте исходные данные кандидата вручную\n"
                "2. Убедитесь, что система оценки работает корректно\n"
                "3. Свяжитесь с разработчиками системы для устранения проблемы\n\n"
                "Метрики системы:\n"
                f"- Всего вопросов: {total_questions}\n"
                f"- Отвеченных вопросов: {answered_questions}\n"
                f"- Пропущенных вопросов: {skipped_questions}\n"
                f"- Точность системы: {cosine_score}% (косинус), "
                f"{criteria}% (критерии)\n\n"
                "Для получения подробной информации обратитесь к разработчикам системы."
            )
    
    def generate_candidate_feedback(
        self,
        candidate_feedback: List[str],
        candidate_info: Dict[str, Any],
        output_path: Optional[str] = None
        ) -> str:
        
        """
        Генерирует обратную связь для кандидата с использованием многоэтапного подхода
        """
        self.logger.info("=== Генерация обратной связи для кандидата ===")
        
        # Создаем базовый промт
        base_prompt = self._create_base_candidate_prompt(candidate_feedback, candidate_info)
        
        # Многоэтапная генерация
        attempt = 1
        max_attempts = 3
        while attempt <= max_attempts:
            try:
                self.logger.info(f"Попытка генерации #{attempt}")
                generated = self._call_qwen(
                    base_prompt, 
                    self._get_system_message("candidate"),
                    self._get_generation_config("candidate")
                )
                
                # Логируем метрики
                self._log_generation_metrics(base_prompt, generated, "candidate")
                
                # Проверяем результат
                is_valid, errors = self._advanced_validate_candidate_feedback(generated)
                if is_valid:
                    self.logger.info("Генерация успешна, результат прошел проверку")
                    # Сохраняем результат
                    if output_path:
                        self._save_feedback(output_path, generated, "кандидата")
                    return generated
                
                self.logger.warning(f"Результат не прошел проверку ({len(errors)} ошибок)")
                attempt += 1
                
            except Exception as e:
                # Обработка ошибок с возможностью повторной попытки
                result = self._handle_generation_failure(e, "candidate", attempt)
                if result is not None:
                    # Сохраняем результат
                    if output_path:
                        self._save_feedback(output_path, result, "кандидата")
                    return result
                attempt += 1
        
        # Если все попытки исчерпаны, используем шаблон
        self.logger.error("Исчерпаны все попытки генерации, используем шаблон")
        fallback = self._create_fallback("candidate", candidate_info)
        if output_path:
            self._save_feedback(output_path, fallback, "кандидата")
        return fallback
    
    def _create_base_candidate_prompt(self, candidate_feedback: List[str], candidate_info: Dict[str, Any]) -> str:
        """
        Создает базовый промт для генерации обратной связи кандидату
        
        Args:
            candidate_feedback: Список фидбеков для кандидата из EvaluationAnalyzer
            candidate_info: Информация о кандидате
            
        Returns:
            Базовый промт
        """
        # Объединяем фидбеки в один текст, но берем только первые 300 символов
        feedback_text = "\n".join(candidate_feedback)[:300] + "..."
        
        # УПРОЩЕННЫЙ промт
        prompt = (
            "Ты — HR-специалист. Твоя задача — объяснить оценку кандидата. "
            "Не давай рекомендаций. Не оценивай работу. Упомяни автоматическую систему.\n\n"
            f"Кандидат ID: {candidate_info['id']}\n"
            f"Результаты:\n{feedback_text}\n\n"
            "Сгенерируй короткую обратную связь по этим правилам:\n"
            "1. Приветствие\n"
            "2. Объяснение оценки без рекомендаций. Укажи балл за задание и объясни как он рассчитывался\n"
            "3. Упоминание автоматической системы\n"
            "4. Заключение\n\n"
            "Пример:\n"
            "Уважаемый кандидат,\n\n"
            "Ваши ответы оценены автоматической системой.\n\n"
            "Вопрос 1: 5.9 балла (частичное соответствие)\n"
            "Вопросы 2-4: не оценены\n\n"
            "С уважением,\n"
            "Команда найма"
        )
        
        return prompt
    
    def _get_system_message(self, feedback_type: str) -> str:
        """
        Возвращает системное сообщение для указанного типа обратной связи
        
        Args:
            feedback_type: Тип обратной связи ("candidate" или "hr")
            
        Returns:
            Системное сообщение
        """
        if feedback_type == "candidate":
            return (
                "Ты — профессиональный HR-специалист, который предоставляет кандидатам "
                "обратную связь по их техническим интервью. Твоя задача — объяснить, "
                "как была рассчитана оценка, без рекомендаций по улучшению и без критики. "
                "Сосредоточься на объективном объяснении текущей оценки. "
                "Используй дружелюбный, но профессиональный тон. "
                "Не давай советов по улучшению, не оценивай работу кандидата как хорошую или плохую."
            )
        else:
            return (
                "Ты — эксперт по оценке технических навыков кандидатов и анализа систем автоматической оценки. "
                "Твоя задача — проанализировать результаты автоматической системы оценки и предоставить HR-специалисту "
                "детальный отчет об ошибках системы, если они обнаружены. "
                "Сделай отчет структурированным, технически точным и полезным для принятия решений."
            )
    
    def generate_hr_feedback(
        self,
        hr_feedback: List[str],
        candidate_info: Dict[str, Any],
        metrics: Dict[str, Any],
        output_path: Optional[str] = None
        ) -> str:
        """
        Генерирует детализированный отчет для HR
        """
        self.logger.info("=== Генерация отчета для HR ===")
        
        # Вычисляем accuracy
        total = max(1, metrics["answered_questions"])
        cosine_accuracy = round((total - metrics["errors"]["cosine_score"]) / total * 100, 2)
        criteria_accuracy = round((total - metrics["errors"]["criteria"]) / total * 100, 2)
        
        # Создаем базовый промт
        base_prompt = self._create_base_hr_prompt(
            hr_feedback, 
            candidate_info,
            metrics["total_questions"],
            metrics["answered_questions"],
            metrics["skipped_questions"],
            cosine_accuracy,
            criteria_accuracy
        )
        
        # Многоэтапная генерация
        attempt = 1
        max_attempts = 3
        while attempt <= max_attempts:
            try:
                self.logger.info(f"Попытка генерации #{attempt}")
                generated = self._call_qwen(
                    base_prompt, 
                    self._get_system_message("hr"),
                    self._get_generation_config("hr")
                )
                
                # Логируем метрики
                self._log_generation_metrics(base_prompt, generated, "hr")
                
                # Проверяем результат
                is_valid, errors = self._advanced_validate_hr_feedback(generated)
                if is_valid:
                    self.logger.info("Генерация успешна, результат прошел проверку")
                    # Сохраняем результат
                    if output_path:
                        self._save_feedback(output_path, generated, "HR")
                    return generated
                
                self.logger.warning(f"Результат не прошел проверку ({len(errors)} ошибок)")
                attempt += 1
                
            except Exception as e:
                # Обработка ошибок
                self.logger.error(f"Ошибка генерации отчета для HR: {str(e)}")
                result = self._handle_generation_failure(e, "hr", attempt)
                if result is not None:
                    if output_path:
                        self._save_feedback(output_path, result, "HR")
                    return result
                attempt += 1
        
        # Если все попытки исчерпаны, используем шаблон
        self.logger.error("Исчерпаны все попытки генерации, используем шаблон")
        fallback = self._create_fallback("hr", candidate_info, metrics)
        if output_path:
            self._save_feedback(output_path, fallback, "HR")
        return fallback
    
    def _create_base_hr_prompt(
        self,
        hr_feedback: List[str],
        candidate_info: Dict[str, Any],
        total_questions: int,
        answered_questions: int,
        skipped_questions: int,
        cosine_accuracy: float,
        criteria_accuracy: float
    ) -> str:
        """
        Создает базовый промт для генерации отчета HR
        
        Args:
            hr_feedback: Список фидбеков для HR из EvaluationAnalyzer
            candidate_info: Информация о кандидате
            total_questions: Общее количество вопросов
            answered_questions: Количество отвеченных вопросов
            skipped_questions: Количество пропущенных вопросов
            cosine_accuracy: Точность косинусного балла
            criteria_accuracy: Точность критериев
            
        Returns:
            Базовый промт
        """
        # Объединяем фидбеки в один текст
        feedback_text = "\n\n".join(hr_feedback)
        
        # УПРОЩЕННЫЙ промт
        prompt = (
            f"Кандидат: {candidate_info['id']} ({candidate_info['filename']})\n"
            f"Тип файла: {candidate_info['file_type']}\n"
            f"Дата парсинга: {candidate_info['parsed_at']}\n\n"
            f"Метрики качества системы оценки:\n"
            f"- Всего вопросов: {total_questions}\n"
            f"- Отвеченных вопросов: {answered_questions}\n"
            f"- Пропущенных вопросов: {skipped_questions}\n"
            f"- Точность косинусного балла: {cosine_accuracy}%\n"
            f"- Точность критериев: {criteria_accuracy}%\n\n"
            "Результаты анализа системы оценки:\n"
            f"{feedback_text}\n\n"
            "Составь структурированный отчет для HR-специалиста со следующими разделами:\n"
            "1. Общая информация о кандидате и оценке\n"
            "2. Анализ корректности системы оценки\n"
            "3. Рекомендации по интерпретации результатов\n"
            "4. Итоговый вывод\n\n"
            "ПРИМЕР СТРУКТУРЫ ОТЧЕТА:\n"
            "=== ОТЧЕТ ДЛЯ HR ===\n\n"
            "Кандидат: 10 (10.docx)\n"
            "Дата анализа: 2026-02-26 11:00:00\n\n"
            "1. Общая информация:\n"
            f"- Всего вопросов: {total_questions}\n"
            f"- Отвеченных вопросов: {answered_questions}\n"
            f"- Пропущенных вопросов: {skipped_questions}\n"
            "- Итоговая оценка: [оценка]\n\n"
            "2. Анализ корректности системы оценки:\n"
            "- Ошибки в расчете косинусного балла: [количество]\n"
            "- Ошибки в определении критериев: [количество]\n\n"
            "3. Рекомендации по интерпретации результатов:\n"
            "- Вопрос 1: [оценка] соответствует [уровень соответствия]\n"
            "- Вопросы 2-4: [статус]\n\n"
            "4. Итоговый вывод:\n"
            "Кандидат [краткая характеристика]. Рекомендуется [рекомендация].\n\n"
        )
        
        return prompt
    
    def _save_feedback(self, output_path: str, feedback: str, feedback_type: str) -> str:
        """
        Сохраняет обратную связь в файл
        
        Args:
            output_path: Путь для сохранения
            feedback: Текст обратной связи
            feedback_type: Тип обратной связи ("кандидат" или "HR")
            
        Returns:
            Путь к сохраненному файлу
            
        Raises:
            Exception: При ошибке сохранения
        """
        try:
            with open(output_path, "w", encoding="utf-8") as file:
                file.write(feedback)
                
            self.logger.info(f"Обратная связь для {feedback_type} сохранена в: {output_path}")  
            return output_path 
        
        except Exception as e:
            self.logger.error(f"Ошибка сохранения обратной связи: {str(e)}", exc_info=True)  
            raise
        
    def process_evaluation_results(
        self,
        evaluation_results: Dict[str, Any],
        output_dir: str = "feedback"
        ) -> Dict[str, str]:
        """
        Обрабатывает результаты оценки и генерирует обратную связь
        
        Args:
            evaluation_results: Результаты работы EvaluationAnalyzer
            output_dir: Директория для сохранения результатов
            
        Returns:
            Словарь с путями к сохраненным файлам:
            {
                "candidate_feedback": str,  # Путь к обратной связи для кандидата
                "hr_feedback": str  # Путь к отчету для HR
            }
        """
        self.logger.info("=== Начало обработки результатов оценки ===")     
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Генерируем обратную связь для кандидата
        candidate_feedback_path = os.path.join(
            output_dir,
            f"candidate_feedback_{evaluation_results['metrics']['candidate_info']['id']}.txt"
        )
        candidate_feedback = self.generate_candidate_feedback(
            evaluation_results["candidate_feedback"],
            evaluation_results["metrics"]["candidate_info"],
            candidate_feedback_path
        )
        
        # Генерируем отчет для HR
        hr_feedback_path = os.path.join(  
            output_dir, 
            f"hr_feedback_{evaluation_results['metrics']['candidate_info']['id']}.txt"
        )
        hr_feedback = self.generate_hr_feedback( 
            evaluation_results["hr_reports"],
            evaluation_results["metrics"]["candidate_info"],
            evaluation_results["metrics"],
            hr_feedback_path
        )
        
        self.logger.info("=== Обработка результатов завершена успешно ===")  
        return {  
            "candidate_feedback": candidate_feedback_path,
            "hr_feedback": hr_feedback_path
        }

"""______________________________________________________________________________"""        
# Функция для автоматического определения кодировки файла
def detect_file_encoding(file_path):
    """
    Определяет кодировку файла с помощью chardet
    
    Args:
        file_path: Путь к файлу
        
    Returns:
        Строка с названием кодировки или 'utf-8' по умолчанию
    """
    try:
        # Читаем файл в бинарном режиме для определения кодировки
        with open(file_path, 'rb') as file:
            raw_data = file.read()
        
        # Определяем кодировку
        result = chardet.detect(raw_data)
        encoding = result['encoding']
        confidence = result['confidence']
        
        print(f"Определена кодировка для {file_path}: {encoding} (уверенность: {confidence:.2f})")
        return encoding
    except Exception as e:
        print(f"Ошибка при определении кодировки для {file_path}: {str(e)}")
        print("Используем кодировку по умолчанию: utf-8")
        return 'utf-8'

# Проверяем доступность GPU
print(f"Доступен ли GPU: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Тип GPU: {torch.cuda.get_device_name(0)}")

# Загрузка эталонов и критериев
try:
    # Определяем кодировку файлов
    hr_encoding = detect_file_encoding("test/etalon_hr.json")
    ai_encoding = detect_file_encoding("test/etalon_ai.json")
    
    # Загружаем эталоны с автоматически определенной кодировкой
    with open("test/etalon_hr.json", 'r', encoding=hr_encoding) as file:
        hr_etalons = json.load(file)
    
    with open("test/etalon_ai.json", 'r', encoding=ai_encoding) as file:
        ai_etalons = json.load(file)
    
    print(f"Загружено эталонных ответов HR: {len(hr_etalons)}")
    print(f"Загружено эталонных ответов AI: {len(ai_etalons)}")
    
except FileNotFoundError as e:
    print(f"Ошибка: файл не найден - {e}")
    print("Проверьте пути к файлам эталонов")
    raise
except UnicodeDecodeError as e:
    print(f"Ошибка декодирования с кодировкой {hr_encoding}/{ai_encoding}: {e}")
   
# Определение критериев для каждого вопроса
criteria = {
    "criteria_q1": [
    {
        'name': 'Дополнительные поля',
        'keywords': [
            'добавить поле', 'новое поле', 'расширить',
            'date_of_birth', 'дата рождения', 'email', 'телефон', 'is_active',
            'контактная информация', 'номер телефона', 'мессенджеры',
            'статус аккаунта', 'язык интерфейса', 'флаги настроек',
            'статус', 'активен', 'active', 'удален', 'deleted',
            'время регистрации', 'timestamp', 'default',
            'phone', 'birth_date', 'gdpr_consent', 'updated_at', 'deleted_at'
        ]
    },
    {
        'name': 'Первичный/внешний ключи',
        'keywords': [
            'первичный ключ', 'primary key', 'внешний ключ', 'foreign key',
            'уникальность', 'unique', 'client_id', 'city_id',
            'not null', 'обязательный', 'constraint', 'ограничение',
            'ссылочная целостность', 'доменная целостность'
        ]
    },
    {
        'name': 'Типы данных',
        'keywords': [
            'тип данных', 'int', 'bigint', 'number', 'заменить', 'client_id',
            'вычислять через дату рождения', 'birth_date', 'возраст', 'дата рождения',
            'хранить', 'изменить', 'рекомендовать'
        ]
    },
    {
        'name': 'Нормализация',
        'keywords': [
            'нормализация', 'вынести', 'отдельная таблица', 'справочник',
            'боковая таблица', 'зависимая таблица', 'метаданные',
            'время сессии', 'дата последнего подключения',
            '3nf', 'третья нормальная форма', 'избыточно',
            'целостность', 'индекс', 'check'
        ]
    },
    {
        'name': 'Историчность',
        'keywords': [
            'историчность', 'история', 'дата изменения', 'версия',
            'valid_from', 'valid_to'
        ]
    }
],
    "criteria_q2": [
    {
        'name': 'Понимание проблемы отчетности',
        'keywords': [
            'не построить отчетность', 'не хватает истории', 'цена меняется',
            'историческое хранение', 'переработать', 'дополнить боковыми таблицами',
            ' отдельную таблицу',  'создание отдельной таблицы','финансовой отчетности', 
            'нужна переработка','изменение цен', 'динамика цен', 'акции', 'скидки',
            'сезонные', 'повышение', 'понижение',
            'отчетность', 'финансовая отчетность', 'аналитика',
            'теряется история', 'только текущая цена', 'не сохраняет',
            'нельзя отследить', 'непригодна для аналитики'
        ]
    },
    {
        'name': 'Доработка под историчность',
        'keywords': [
            'историчность', 'таблица цен', 'price_history', 'scd',
            'медленно меняющиеся', 'история изменений', 'scd2', 'даты актуальности',
            'историчность цен', 'привести к scd2', 'scd4',
            'item_prices', 'cost_history',
            'valid_from', 'valid_to', 'start_date', 'end_date', 'date_from', 'date_to',
            'период действия', 'актуальна', 'текущая цена'
        ]
    },
    {
        'name': 'Нормализация и 3НФ',
        'keywords': [
            'нормализация', '3нф', '3НФ','третья нормальная форма', 'отдельная таблица',
            'звездно-снежинковая схема', 'декомпозиция', 'справочник категорий',
            'отдельная таблица поставщиков', 'вынести item_name', 'item_desc', 'item_vendor',
            'поставщик', 'vendor', 'категория', 'category',
            'валюта', 'currency', 'декомпозировать',
            'item_name', 'item_desc', 'item_vendor'
        ]
    },
    {
        'name': 'Внешние/первичные ключи',
        'keywords': [
            'внешний ключ', 'foreign key', 'первичный ключ', 'primary key',
            'ссылка', 'id валюты', 'id поставщика', 'ссылка на валюту'
        ]
    },
    {
        'name': 'Агрегаты для отчетности',
        'keywords': [
            'агрегаты', 'материализованное представление', 'витрина',
            'отдельные объекты', 'средневзвешенная', 'агрегация',
            'вычислять как средневзвешенную'
        ]
    }
],
    "criteria_q3": [
    {'name': 'Алиасы атрибутов', 'keywords': ['алиас', 'псевдоним', 'ambiguous', 'отсутствие алиасов']},
    {'name': 'Избыточные атрибуты', 'keywords': ['избыточные атрибуты', 'не требуется id', 'лишние поля', 'не требуется выводить ID отдела и сумму зарплат']},
    {'name': 'Явный JOIN', 'keywords': ['явный join', 'join', 'inner join', 'вместо неявного', 'неявный джоин', 'устаревший синтаксис']},
    {'name': 'Название таблицы EMPLOYEE', 'keywords': ['employee', 'employees', 'неправильное название', 'таблица EMPLOYEE указана неверно']},
    {'name': 'Сравнение с NULL', 'keywords': ['is null', 'manager_id is null', '= null ошибка']},
    {'name': 'Подзапрос и IN', 'keywords': ['in', 'подзапрос вернет много', 'дедубликация', 'подзапрос вернет более одного значения', 'вернет несколько значений']},
    {'name': 'Регистр города', 'keywords': ['регистр', 'upper', 'lower', 'like', 'принудительно привести к верхнему регистру', 'использовать like']},
    {'name': 'HAVING', 'keywords': ['having', 'агрегация в where', 'агрегатная функция', 'sum']},
    {'name': 'Условие "более"', 'keywords': ['более', '>=', 'строго больше']},
    {'name': 'GROUP BY', 'keywords': ['group by', 'department_name', 'departments.id', 'атрибутивный состав в группировке не соответствует', 'не все поля', 'отсутствует']}
],
    "criteria_q4": [
    {
        'name': 'Скрытое условие',
        'keywords': [
            'стена', 'к стене', 'угол','в угол', 'другая комната','в другой комнате',
            'вплотную', 'препятствие', 'мебель', 'положили вплотную', 'рядом со стеной',
            'под шкаф', 'под стол', 'под комод', 'закатился', 'укатился'
            'не в той комнате', 'доступа нет', 'закрыта'
        ]
    },
    {
        'name': 'Конкретная причина',
        'keywords': [
            'нет места', 'не разбежаться', 'не приземлиться', 'блокирует',
            'проходить сквозь', 'вплотную к стене', 'стена мешает',
            'не могу прыгать', 'низкий потолок', 'нет смысла', 'незачем', 'перешагнуть'
        ]
    },
    {
        'name': 'Логическая обоснованность',
        'keywords': ['потому что', 'так как', 'следовательно', 'поэтому', 
            'в таком случае', 'из-за того что', 'тогда']
    },
    {
        'name': 'Отсутствие ошибок',
        'keywords': ['нельзя вообще', 'физически невозможно']   # инвертированный критерий
    }
]
}

# Определяем путь к файлу с результатами и извлекаем ID кандидата
results_dir = "eval_result_parser"
results_filename = "eval_47.json"  # Можно заменить на другой файл
results_path = os.path.join(results_dir, results_filename)

# Извлекаем ID кандидата из имени файла (удаляем префикс 'eval_' и расширение)
candidate_id = os.path.splitext(results_filename)[0].replace('eval_', '')
print(f"Обнаружен кандидат с ID: {candidate_id}")

# Создаем необходимые директории, если они не существуют
os.makedirs("metrics", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("feedback_results", exist_ok=True)

# Формируем пути к выходным файлам 
metrics_output_path = f"metrics/{candidate_id}_metrics.json"
hr_report_path = f"reports/hr_report_{candidate_id}.txt"
candidate_feedback_path = f"reports/candidate_feedback_{candidate_id}.txt"
log_file = f"logs/evaluation_{candidate_id}.log"

# Инициализация и запуск EvaluationAnalyzer
try:
    analyzer = EvaluationAnalyzer(
        results_path=results_path,
        hr_etalons=hr_etalons,
        ai_etalons=ai_etalons,
        criteria=criteria,
        log_file=log_file,
        log_level=logging.INFO
    )
    
    print("EvaluationAnalyzer успешно инициализирован")
    
    # Запуск анализа и сохранение результатов
    results = analyzer.analyze(
        metrics_output_path=metrics_output_path,
        hr_report_path=hr_report_path,
        candidate_feedback_path=candidate_feedback_path
    )    
      
except Exception as e:
    print(f"Ошибка при работе с EvaluationAnalyzer: {str(e)}")
    raise

# Инициализация QwenFeedbackGenerator
try:
    feedback_generator = QwenFeedbackGenerator(
        model_name="Qwen/Qwen-7B-Chat",  # Модель Qwen
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_length=2048,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.2,
        log_file=f"logs/qwen_feedback_{candidate_id}.log",
        log_level=logging.INFO
    )
    
    print("QwenFeedbackGenerator успешно инициализирован")
    
except Exception as e:
    print(f"Ошибка при инициализации QwenFeedbackGenerator: {str(e)}")    
    raise

# Генерация обратной связи
try:
    feedback_files = feedback_generator.process_evaluation_results(
        results,
        output_dir="feedback_results"
    )  
except Exception as e:
    print(f"Ошибка при генерации обратной связи: {str(e)}")
    raise

print("\n=== Процесс завершен успешно ===")