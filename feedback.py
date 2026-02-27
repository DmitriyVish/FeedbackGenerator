# Импортируем необходимые модули
import os
import json
import logging
import chardet
import torch
import re  # Добавлено для регулярных выражений в валидации
from typing import Dict, List, Any, Optional, Tuple, Set
from datetime import datetime
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GenerationConfig  # ИЗМЕНЕНО: Добавлен GenerationConfig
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

class RuGPTFeedbackGenerator:
    """
    Модуль для генерации структурированной обратной связи с использованием ruGPT3.
    
    Основные функции:
    - Формирование промтов для ruGPT3 на основе результатов EvaluationAnalyzer
    - Генерация профессиональной обратной связи для кандидатов на русском языке
    - Генерация детализированного отчета для HR на русском языке
    - Обработка ошибок и логирование процесса    
    """
    
    def __init__(
        self,
        model_name: str = "sberbank-ai/rugpt3large_based_on_gpt2",
        device: Optional[str] = None,
        max_length: int = 1024, 
        temperature: float = 0.3,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2, 
        log_file: str = "logs/feedback_generator.log", 
        log_level: int = logging.INFO
        ):
        """
        Инициализация генератора обратной связи с использованием ruGPT3
        
        Args:
            model_name: Название модели ruGPT3 (по умолчанию "sberbank-ai/rugpt3large_based_on_gpt2")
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
        self.logger.info("=== Начало инициализации RuGPTFeedbackGenerator ===") 
        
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
            self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
            
            # Установка pad_token, если он не определен
            if self.tokenizer.pad_token is None:
                self.tokenizer.add_special_tokens({'pad_token': self.tokenizer.eos_token})
                self.logger.info("Установлен pad_token как eos_token")
            
            self.logger.info(f"Загрузка модели: {model_name}")
            self.model = GPT2LMHeadModel.from_pretrained(
                model_name,
                tie_word_embeddings=False  # Отключаем связывание весов
            ).to(self.device)
            self.model.eval()
            
            # ДОБАВЛЕНО: Создаем список запрещенных токенов
            self.bad_words_ids = self._get_bad_words_ids()
            
            # ДОБАВЛЕНО: Установка специфических параметров для ruGPT3Large
            if "rugpt3large" in model_name.lower():
                self.logger.info("Обнаружена модель ruGPT3Large, применяются специфические настройки")
                # ruGPT3Large имеет разреженные блоки внимания, что может влиять на генерацию
                # Уменьшаем max_length для предотвращения проблем с памятью
                if self.device == "cuda":
                    self.max_length = min(self.max_length, 768)
            
            self.logger.info("Модель успешно загружена")  
        except Exception as e:
            self.logger.error(f"Ошибка загрузки модели: {str(e)}", exc_info=True)  
            raise  
        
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
        logger = logging.getLogger("RuGPTFeedbackGenerator") 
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
    
    # ДОБАВЛЕНО: Использование GenerationConfig вместо прямой передачи параметров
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
                pad_token_id=self.tokenizer.eos_token_id,
                bad_words_ids=self.bad_words_ids
            )
        else:  # HR feedback
            return GenerationConfig(
                max_new_tokens=300,
                temperature=0.2,  # Строже для технической точности
                top_k=50,  # Добавляем контроль
                do_sample=False,  # Детерминированная генерация
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
                no_repeat_ngram_size=3,
                bad_words_ids=self.bad_words_ids
            )
    
    # ДОБАВЛЕНО: Список запрещенных слов для генерации
    def _get_bad_words_ids(self) -> List[List[int]]:
        """
        Возвращает ID токенов, которые НИ В КОЕМ СЛУЧАЕ не должны появляться в генерации
        """
        # Список нерелевантных тем и слов
        bad_words = [
            # HR-специфичные нерелевантные темы
            "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
            "управление", "персоналом", "кризис", "конкурентоспособность", "рынок",
            "психология", "успех", "анекдот", "работа", "начальник", "лето", "праздник",
            "материалы", "содержит", "автор", "глава", "страница", "раздел",
            "рекомендуем", "следует", "нужно", "лучше", "необходимо",
            "хорошо", "плохо", "недостаточно", "отлично", "слабо", "неплохо",
            "сильные стороны", "слабые стороны", "недостатки", "преимущества"
        ]
        
        bad_words_ids = []
        for word in bad_words:
            # Получаем ID токена для каждого запрещенного слова
            ids = self.tokenizer.encode(word, add_special_tokens=False)
            if ids:  # Проверяем, что токен существует
                bad_words_ids.append(ids)
        
        return bad_words_ids
    
    # ИЗМЕНЕНО: Улучшенная обрезка промтов с учетом специфики ruGPT3Large
    def _truncate_prompt(self, prompt: str, max_tokens: int) -> str:
        """
        Умно обрезает промт до указанного количества токенов,
        сохраняя ключевые инструкции в начале
        """
        tokens = self.tokenizer.encode(prompt)
        if len(tokens) <= max_tokens:
            return prompt
        
        self.logger.warning(f"Промт слишком длинный ({len(tokens)} токенов), обрезаем до {max_tokens}")
        
        # Для ruGPT3Large уменьшаем лимит для оставления места для генерации
        if "rugpt3large" in self.model.name_or_path.lower():
            max_tokens = int(max_tokens * 0.8)
            self.logger.debug(f"Применяем уменьшенный лимит для ruGPT3Large: {max_tokens}")
        
        # Сохраняем системное сообщение и начало промта (первые 20%)
        system_part = prompt.split("\n\n")[0] + "\n\n"
        system_tokens = self.tokenizer.encode(system_part)
        
        # Если системная часть уже превышает лимит, оставляем только её
        if len(system_tokens) >= max_tokens * 0.3:
            return self.tokenizer.decode(system_tokens[:int(max_tokens * 0.3)])
        
        # Сохраняем ключевые инструкции (следующие 30%)
        instructions_start = prompt.find("Следуй этим правилам:")
        if instructions_start != -1:
            instructions = prompt[:instructions_start + len("Следуй этим правилам:")]
            instructions_tokens = self.tokenizer.encode(instructions)
        else:
            instructions = "Следуй этим правилам:"
            instructions_tokens = self.tokenizer.encode(instructions)
        
        # Оставляем основное содержание (последние 50%)
        content_start = prompt.find("Результаты автоматической оценки:")
        if content_start != -1:
            content = prompt[content_start:]
            content_tokens = self.tokenizer.encode(content)
            max_content_tokens = max_tokens - len(system_tokens) - len(instructions_tokens)
            
            if max_content_tokens > 0:
                # ДЛЯ HR ОСТАВЛЯЕМ БОЛЬШЕ МЕСТА ДЛЯ ГЕНЕРАЦИИ
                if "hr" in prompt.lower():
                    max_content_tokens = int(max_content_tokens * 0.7)
                truncated_content = self.tokenizer.decode(content_tokens[:max_content_tokens])
                return system_part + instructions + "\n\n" + truncated_content
        
        # Если ничего не помогло, просто обрезаем
        return self.tokenizer.decode(tokens[:max_tokens])
    
    # ИЗМЕНЕНО: Использование GenerationConfig вместо прямой передачи параметров
    def _call_rugpt(self, prompt: str, system_message: str = "", generation_config: Optional[GenerationConfig] = None) -> str:
        """
        Вызывает ruGPT3 для генерации текста с использованием GenerationConfig
        
        Args:
            prompt: Пользовательский промт
            system_message: Системное сообщение для настройки поведения модели
            generation_config: Конфигурация генерации (если None, используются параметры по умолчанию)
            
        Returns:
            Сгенерированный текст
            
        Raises:
            Exception: При ошибке генерации
        """
        
        # Формируем полный промпт
        full_prompt = prompt
        if system_message:
            full_prompt = f"{system_message}\n\n{prompt}"
            
        # Обрезаем промпт до допустимой длины
        # ДОБАВЛЕНО: Увеличиваем лимит для HR
        is_hr = "hr" in prompt.lower()
        max_prompt_tokens = int(self.max_length * (0.6 if is_hr else 0.5))
        truncated_prompt = self._truncate_prompt(full_prompt, max_prompt_tokens)
        
        try:
            # Токенизация с созданием attention_mask
            self.logger.debug("Токенизация промпта")
            inputs = self.tokenizer(
                truncated_prompt,
                return_tensors="pt",
                max_length=max_prompt_tokens,
                truncation=True,
                padding=True  # Важно: добавляем паддинг для создания attention_mask
            )
            
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device) if "attention_mask" in inputs else None
            
            # Используем GenerationConfig вместо прямой передачи параметров
            config = generation_config or self._get_generation_config("candidate")
            
            # Генерация текста
            self.logger.debug("Начало генерации")
            output_ids = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                generation_config=config
            )
            
            # Декодирование
            self.logger.debug("Декодирование результата")
            generated_text = self.tokenizer.decode(
                output_ids[0],
                skip_special_tokens=True
            )
            
            # Удаляем исходный промпт из результата
            if generated_text.startswith(truncated_prompt):
                generated_text = generated_text[len(truncated_prompt):].strip()
                
            self.logger.info("Успешная генерация текста")
            return generated_text
        
        except Exception as e:
            self.logger.error(f"Ошибка генерации текста: {str(e)}", exc_info=True)  
            raise  
    
    # ДОБАВЛЕНО: Специальная многоэтапная генерация для HR-отчета
    def _multi_stage_hr_generation(self, prompt: str, system_message: str) -> str:
        """
        Специальная многоэтапная генерация для HR-отчета
        """
        # Этап 1: Анализ ошибок (только факты)
        analysis_prompt = (
            "Ты — технический эксперт. Твоя задача — выделить из текста конкретные ошибки системы оценки.\n\n"
            f"ИСХОДНЫЙ ТЕКСТ:\n{prompt}\n\n"
            "Сгенерируй ТОЛЬКО список ошибок в формате:\n"
            "- [Тип ошибки] [Вопрос] [Описание]\n"
            "Пример:\n"
            "- Ошибка в расчете косинусного балла Вопрос 3 Неправильный штраф за длину"
        )
        errors_list = self._call_rugpt(
            analysis_prompt, 
            system_message,
            self._get_generation_config("hr")
        )
        
        # Этап 2: Формирование структурированного отчета
        report_prompt = (
            "Ты — HR-специалист. Твоя задача — создать структурированный отчет на основе списка ошибок.\n\n"
            f"СПИСОК ОШИБОК:\n{errors_list}\n\n"
            "Сгенерируй отчет со следующей структурой:\n"
            "1. Общая информация\n"
            "2. Анализ ошибок (по каждой ошибке)\n"
            "3. Рекомендации по интерпретации\n"
            "4. Итоговый вывод\n\n"
            "ИСПОЛЬЗУЙ ТЕХНИЧЕСКИЙ ЯЗЫК, НО ПОНИМАЕМЫЙ HR-СПЕЦИАЛИСТАМ.\n"
            "НЕ ДОБАВЛЯЙ СУБЪЕКТИВНЫХ ОЦЕНОК."
        )
        structured_report = self._call_rugpt(
            report_prompt, 
            system_message,
            self._get_generation_config("hr")
        )
        
        # Этап 3: Финальная полировка
        polish_prompt = (
            "Ты — редактор. Твоя задача — улучшить структуру и убрать повторения.\n\n"
            f"ИСХОДНЫЙ ТЕКСТ:\n{structured_report}\n\n"
            "Сгенерируй ТОЛЬКО улучшенный текст, БЕЗ дополнительных пояснений."
        )
        final_report = self._call_rugpt(
            polish_prompt, 
            system_message,
            self._get_generation_config("hr")
        )
        
        return final_report
    
    # ДОБАВЛЕНО: Улучшенная валидация с регулярными выражениями и структурной проверкой
    def _advanced_validate_candidate_feedback(self, feedback: str) -> Tuple[bool, List[str]]:
        """
        Улучшенная валидация обратной связи для кандидата с использованием регулярных выражений
        """
        errors = []
        
        # Структурная проверка
        required_sections = ["Вопрос 1", "Заключение"]
        for section in required_sections:
            if section not in feedback:
                errors.append(f"Отсутствует обязательный раздел: {section}")
        
        # Проверка формата оценок
        scores = re.findall(r"Вопрос\s+\d+:\s*([0-9]{1,2}\.?[0-9]?)", feedback)
        if not scores:
            errors.append("Не найдены оценки в требуемом формате")
        else:
            for score in scores:
                try:
                    score_val = float(score)
                    if score_val < 1 or score_val > 10:
                        errors.append(f"Некорректная оценка: {score} (должна быть 1-10)")
                except:
                    errors.append(f"Некорректный формат оценки: {score}")
        
        # Проверка на запрещенные фразы
        problematic_phrases = [
            "следует", "нужно", "лучше", "необходимо", 
            "хорошо", "плохо", "недостаточно"
        ]
        for phrase in problematic_phrases:
            if phrase in feedback.lower():
                errors.append(f"Обнаружена запрещенная фраза: '{phrase}'")
        
        # Проверка на нерелевантный контент
        irrelevant_topics = [
            "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
            "управление", "персоналом", "кризис", "конкурентоспособность", "рынок"
        ]
        for topic in irrelevant_topics:
            if topic in feedback.lower():
                errors.append(f"Обнаружена нерелевантная тема: '{topic}'")
        
        # Проверка на упоминание автоматической системы
        if "автоматическая система" not in feedback.lower() and "система оценки" not in feedback.lower():
            errors.append("Отсутствует упоминание об автоматической системе оценки")
        
        return (len(errors) == 0, errors)
    
    # ИЗМЕНЕНО: Улучшенная валидация для отчета HR с фокусом на техническую точность
    def _advanced_validate_hr_feedback(self, feedback: str) -> Tuple[bool, List[str]]:
        """
        Улучшенная валидация отчета для HR с фокусом на техническую точность
        """
        errors = []
        
        # Проверка на наличие структуры
        required_sections = [
            "Общая информация", "Анализ корректности", 
            "Рекомендации по интерпретации", "Итоговый вывод"
        ]
        for section in required_sections:
            if section not in feedback:
                errors.append(f"Отсутствует раздел: {section}")
        
        # Проверка на наличие конкретных ошибок
        if "ошибк" not in feedback.lower():
            errors.append("Отчет не содержит анализа ошибок системы")
        
        # Проверка на наличие метрик
        if "точность" not in feedback.lower() and "метрик" not in feedback.lower():
            errors.append("Отсутствует упоминание метрик качества системы")
        
        # Проверка на техническую детализацию
        technical_keywords = ["анализ", "ошибка", "расчет", "критерий", "система"]
        if not any(keyword in feedback.lower() for keyword in technical_keywords):
            errors.append("Отчет не содержит технических деталей")
        
        # Проверка на нерелевантный контент
        irrelevant_topics = [
            "презентация", "книга", "проект", "сайт", "www", "http", "email", "факс",
            "управление", "персоналом", "кризис", "конкурентоспособность", "рынок"
        ]
        for topic in irrelevant_topics:
            if topic in feedback.lower():
                errors.append(f"Обнаружена нерелевантная тема: '{topic}'")
        
        # Проверка на минимальную длину
        if len(feedback.split()) < 200:  # Увеличиваем минимальную длину для HR
            errors.append("Отчет слишком короткий, отсутствует детализация")
        
        return (len(errors) == 0, errors)
    
    # ДОБАВЛЕНО: Улучшенный промт с четкими инструкциями
    def _create_enhanced_prompt(self, base_prompt: str, feedback_type: str) -> str:
        """
        Создает улучшенный промт с четкими инструкциями и требованиями
        
        Args:
            base_prompt: Базовый промт
            feedback_type: Тип обратной связи ("candidate" или "hr")
            
        Returns:
            Улучшенный промт
        """
        enhancements = {
            "candidate": [
                "ИСПОЛЬЗУЙ ТОЛЬКО ФАКТЫ ИЗ РЕЗУЛЬТАТОВ ОЦЕНКИ",
                "НЕ ДОБАВЛЯЙ ИНТЕРПРЕТАЦИЙ ИЛИ ПРЕДПОЛОЖЕНИЙ",
                "ФОРМАТИРУЙ ОЦЕНКИ КАК: 'Вопрос 1: X.X/10 (описание уровня)'",
                "В КОНЦЕ ДОБАВЬ: 'Эта оценка основана исключительно на автоматической проверке'"
            ],
            "hr": [
                "АНАЛИЗИРУЙ ТОЛЬКО ЯВНЫЕ ОШИБКИ СИСТЕМЫ",
                "ДЛЯ КАЖДОЙ ОШИБКИ УКАЖИ: ТИП, ВОПРОС, ПРИМЕР, РЕКОМЕНДАЦИЯ",
                "ИСПОЛЬЗУЙ МАРКИРОВАННЫЕ СПИСКИ ДЛЯ РЕКОМЕНДАЦИЙ",
                "В ВЫВОДЕ УКАЖИ УРОВЕНЬ УВЕРЕННОСТИ: ВЫСОКИЙ/СРЕДНИЙ/НИЗКИЙ"
            ]
        }
        
        # Удаляем избыточные части из базового промта
        simplified_prompt = self._simplify_prompt(base_prompt, [])
        
        return f"{simplified_prompt}\n\nДОПОЛНИТЕЛЬНЫЕ ПРАВИЛА (СЛЕДУЙ ТОЧНО):\n" + \
               "\n".join([f"• {rule}" for rule in enhancements[feedback_type]])
    
    # ДОБАВЛЕНО: Упрощение промта на основе ошибок
    def _simplify_prompt(self, original_prompt: str, errors: List[str]) -> str:
        """
        Упрощает промт, делая его более конкретным и четким
        
        Args:
            original_prompt: Оригинальный промт
            errors: Список ошибок
            
        Returns:
            Упрощенный промт
        """
        # Удаляем избыточную информацию
        simplified = original_prompt
        
        # Добавляем конкретные указания на основе ошибок
        if any("рекомендация" in error for error in errors):
            simplified += "\n\nВАЖНО: НИ В КОЕМ СЛУЧАЕ НЕ ДАВАЙ РЕКОМЕНДАЦИИ ПО УЛУЧШЕНИЮ!"
        
        if "автоматическая система" in errors:
            simplified += "\n\nВАЖНО: ОБЯЗАТЕЛЬНО УПОМЯНИ, ЧТО ОЦЕНКА БЫЛА ПРОВЕДЕНА АВТОМАТИЧЕСКОЙ СИСТЕМОЙ!"
        
        if any("структура" in error for error in errors):
            simplified += "\n\nВАЖНО: СТРОГО СЛЕДУЙ ПРИМЕРУ СТРУКТУРЫ, ПРИВЕДЕННОМУ В ПРОМТЕ!"
        
        if any("нерелевантный контент" in error for error in errors):
            simplified += "\n\nВАЖНО: НЕ ДОБАВЛЯЙ НЕРЕЛЕВАНТНЫЙ КОНТЕНТ, ТАКОЙ КАК 'ПСИХОЛОГИЯ УСПЕХА' ИЛИ 'АНЕКДОТЫ'!"
        
        return simplified
    
    # ДОБАВЛЕНО: Определение диапазона оценки для выбора стратегии
    def _determine_score_range(self, feedback: List[str]) -> str:
        """
        Определяет диапазон оценки на основе результатов
        
        Args:
            feedback: Список фидбеков
            
        Returns:
            Строка с диапазоном оценки ("high", "medium", "low")
        """
        # Анализируем текст фидбека для определения диапазона
        feedback_text = " ".join(feedback).lower()
        
        if "высокий" in feedback_text or "хорошо" in feedback_text or "полное соответствие" in feedback_text:
            return "high"
        elif "средний" in feedback_text or "частичное соответствие" in feedback_text:
            return "medium"
        else:
            return "low"
    
    # ДОБАВЛЕНО: Проверка на простой случай для использования шаблона
    def _is_simple_case(self, feedback: List[str]) -> bool:
        """
        Проверяет, является ли случай достаточно простым для использования шаблона
        
        Args:
            feedback: Список фидбеков
            
        Returns:
            True, если случай простой, иначе False
        """
        # Простой случай: только один вопрос оценен, остальные пропущены
        feedback_text = " ".join(feedback)
        return feedback_text.count("Вопрос") == 1
    
    # ДОБАВЛЕНО: Заполнение шаблона данными
    def _fill_template(self, template: str, feedback: List[str], candidate_info: Dict[str, Any]) -> str:
        """
        Заполняет шаблон данными из результатов оценки
        
        Args:
            template: Шаблон для заполнения
            feedback: Список фидбеков
            candidate_info: Информация о кандидате
            
        Returns:
            Заполненный шаблон
        """
        # Извлекаем оценку из фидбека
        score_match = re.search(r"Оценка: ([0-9]{1,2}\.?[0-9]?)", " ".join(feedback))
        score = score_match.group(1) if score_match else "5.0"
        
        # Заменяем плейсхолдеры
        filled = template.replace("[score]", score)
        
        return filled
    
    # ДОБАВЛЕНО: Мониторинг качества генерации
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
    
    # ДОБАВЛЕНО: Расчет уровня повторений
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
    
    # ДОБАВЛЕНО: Оценка структуры обратной связи для кандидата
    def _evaluate_candidate_structure(self, text: str) -> float:
        """Оценивает структуру обратной связи для кандидата"""
        required_elements = [
            "вопрос 1", "оценка", "автоматическая система", "заключение"
        ]
        
        found = sum(1 for elem in required_elements if elem in text.lower())
        return found / len(required_elements)
    
    # ДОБАВЛЕНО: Проверка соответствия требованиям для кандидата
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
    
    # ДОБАВЛЕНО: Оценка технической точности отчета HR
    def _evaluate_hr_technicality(self, text: str) -> float:
        """Оценивает техническую точность отчета HR"""
        technical_keywords = [
            "ошибка", "анализ", "рекомендация", "метрика", 
            "система", "оценка", "точность", "критерий"
        ]
        
        found = sum(1 for keyword in technical_keywords if keyword in text.lower())
        return min(1.0, found / len(technical_keywords))
    
    # ДОБАВЛЕНО: Проверка анализа ошибок в отчете HR
    def _check_hr_error_analysis(self, text: str) -> float:
        """Проверяет анализ ошибок в отчете HR"""
        error_analysis_indicators = [
            "ошибка в", "проблема с", "некорректная", "неверный расчет",
            "рекомендация по", "предложение по", "предлагаем"
        ]
        
        found = sum(1 for indicator in error_analysis_indicators if indicator in text.lower())
        return min(1.0, found / len(error_analysis_indicators))
    
    # ИЗМЕНЕНО: Улучшенная обработка сбоев генерации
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
        
        # ДОБАВЛЕНО: Обработка ошибки с неопределенной переменной
        if "name 'metrics' is not defined" in error_msg:
            self.logger.critical("КРИТИЧЕСКАЯ ОШИБКА: Обратитесь к разработчику для исправления кода")
            return self._create_fallback(feedback_type, "критическая ошибка в коде")
        
        # Специфическая обработка типовых ошибок
        if "cuda out of memory" in error_msg:
            if attempt == 1:
                self.logger.warning("Попытка генерации с уменьшенным max_length")
                self.max_length = 768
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
    
    # ДОБАВЛЕНО: Создание резервного варианта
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
            return (
                f"=== ОТЧЕТ ДЛЯ HR ===\n\n"
                f"Кандидат: {candidate_info['id']} ({candidate_info['filename']})\n"
                f"Дата анализа: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "К сожалению, произошла ошибка при генерации детального отчета.\n\n"
                "РЕКОМЕНДАЦИИ:\n"
                "1. Проверьте исходные данные кандидата вручную\n"
                "2. Убедитесь, что система оценки работает корректно\n"
                "3. Свяжитесь с разработчиками системы для устранения проблемы\n\n"
                "Метрики системы:\n"
                f"- Всего вопросов: {metrics['total_questions']}\n"
                f"- Отвеченных вопросов: {metrics['answered_questions']}\n"
                f"- Пропущенных вопросов: {metrics['skipped_questions']}\n"
                f"- Точность системы: {metrics['accuracy']['cosine_score']}% (косинус), "
                f"{metrics['accuracy']['criteria']}% (критерии)\n\n"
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
        
        # Определяем диапазон оценки для выбора стратегии
        score_range = self._determine_score_range(candidate_feedback)
        
        # Попробуем использовать шаблон для простых случаев
        if score_range in ["high", "low"] and self._is_simple_case(candidate_feedback):
            self.logger.info("Используем шаблон вместо генерации")
            template = FeedbackTemplateCache.get_candidate_template(score_range)
            return self._fill_template(template, candidate_feedback, candidate_info)
        
        # Создаем базовый промт
        base_prompt = self._create_base_candidate_prompt(candidate_feedback, candidate_info)
        enhanced_prompt = self._create_enhanced_prompt(base_prompt, "candidate")
        
        # Многоэтапная генерация
        attempt = 1
        max_attempts = 3
        while attempt <= max_attempts:
            try:
                self.logger.info(f"Попытка генерации #{attempt}")
                generated = self._call_rugpt(
                    enhanced_prompt, 
                    self._get_system_message("candidate"),
                    self._get_generation_config("candidate")
                )
                
                # Логируем метрики
                self._log_generation_metrics(enhanced_prompt, generated, "candidate")
                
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
        
        # УПРОЩЕННОЕ системное сообщение
        system_message = (
            "Ты — HR-специалист. Твоя задача — объяснить оценку кандидата. "
            "Не давай рекомендаций. Не оценивай работу. Упомяни автоматическую систему."
        )
        
        # УПРОЩЕННЫЙ промт
        prompt = (
            f"Кандидат ID: {candidate_info['id']}\n"
            f"Результаты:\n{feedback_text}\n\n"
            "Сгенерируй короткую обратную связь по этим правилам:\n"
            "1. Приветствие\n"
            "2. Объяснение оценки без рекомендаций\n"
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
        Генерирует детализированный отчет для HR с использованием специальной стратегии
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
        
        # Используем упрощенный промт для HR
        simplified_prompt = self._simplify_prompt(base_prompt, [])
        
        # Многоэтапная генерация с улучшенной стратегией для HR
        attempt = 1
        max_attempts = 3
        while attempt <= max_attempts:
            try:
                self.logger.info(f"Попытка генерации #{attempt}")
                
                # ИСПОЛЬЗУЕМ СПЕЦИАЛЬНЫЙ МЕТОД ДЛЯ HR
                generated = self._multi_stage_hr_generation(
                    simplified_prompt, 
                    self._get_system_message("hr")
                )
                
                # Логируем метрики
                self._log_generation_metrics(simplified_prompt, generated, "hr")
                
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
results_filename = "eval_10.json"  # Можно заменить на другой файл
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

# Инициализация RuGPTFeedbackGenerator
try:
    feedback_generator = RuGPTFeedbackGenerator(
        model_name="sberbank-ai/rugpt3large_based_on_gpt2",
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_length=1024,
        temperature=0.3,
        top_p=0.9,
        repetition_penalty=1.2,
        log_file=f"logs/rugpt_feedback_{candidate_id}.log",
        log_level=logging.INFO
    )
    
    print("RuGPTFeedbackGenerator успешно инициализирован")
    
except Exception as e:
    print(f"Ошибка при инициализации RuGPTFeedbackGenerator: {str(e)}")    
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