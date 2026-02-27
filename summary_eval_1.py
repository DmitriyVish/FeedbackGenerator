import json
import re
import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

class EvaluationAnalyzer:
    """
    Класс для анализа корректности автоматизированной системы оценки ответов кандидатов.
    
    Основные функции:
    - Проверка точности расчетов системы оценки
    - Генерация отчетов для HR с выявлением ошибок
    - Создание прозрачного фидбека для кандидатов с объяснением текущей оценки
    - Сбор метрик качества системы оценки
    
    Особенности:
    - Работает с JSON-файлами, где один файл соответствует одному кандидату
    - Корректно обрабатывает отсутствующие ответы на отдельные вопросы
    - Учитывает предупреждения из исходного JSON
    - Не содержит рекомендаций по улучшению, только объяснение текущей оценки
    - Корректно обрабатывает структуру критериев как в предоставленных примерах
    """
    
    def __init__(
        self,
        results_path: str,
        hr_etalons: List[Dict],
        ai_etalons: List[Dict],
        criteria: Dict,
        log_file: str = "logs/evaluation_analyzer.log",
        log_level: int = logging.INFO
    ):
        """
        Инициализация анализатора с поддержкой логирования и метрик
        
        Args:
            results_path: Путь к JSON-файлу с результатами оценки кандидата
            hr_etalons: Список эталонных ответов от HR
            ai_etalons: Список эталонных ответов от AI
            criteria: Словарь с критериями оценки
            log_file: Путь к файлу логов (по умолчанию "evaluation_analyzer.log")
            log_level: Уровень логирования (по умолчанию logging.INFO)
        """
        # Настройка логгера
        self.logger = self._setup_logger(log_file, log_level)
        self.logger.info("=== Начало инициализации EvaluationAnalyzer ===")
        self.logger.info(f"Загрузка результатов из: {results_path}")
        
        # Загрузка данных
        try:
            self.results = self._load_json(results_path)
            self.candidate_info = self._extract_candidate_info()
            self.hr_etalons = {str(item["task_number"]): item["content"] for item in hr_etalons}
            self.ai_etalons = {str(item["task_number"]): item["content"] for item in ai_etalons}
            self.criteria = criteria
            self.cosine_lo = 0.45
            self.cosine_hi = 0.9
            
            # Инициализация метрик
            self.metrics = {
                "total_questions": len(self.results["results"]),
                "answered_questions": 0,
                "skipped_questions": 0,
                "errors": {
                    "cosine_score": 0,
                    "criteria": 0,
                    "combined_score": 0,
                    "length_penalty": 0,
                    "final_score": 0
                },
                "detailed_errors": [],
                "candidate_info": self.candidate_info,
                "analysis_timestamp": datetime.now().isoformat()
            }
            
            self.logger.info(f"Данные успешно загружены для кандидата {self.candidate_info['id']}")
            self.logger.info(f"Обнаружено вопросов: {self.metrics['total_questions']}")
            self.logger.info(f"Кандидат: {self.candidate_info['filename']} ({self.candidate_info['file_type']})")
            
        except Exception as e:
            self.logger.error(f"Ошибка инициализации: {str(e)}", exc_info=True)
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
        logger = logging.getLogger("EvaluationAnalyzer")
        logger.setLevel(log_level)
        # Очистка существующих обработчиков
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
    
    
    def _extract_candidate_info(self) -> Dict[str, Any]:
        """
        Извлекает информацию о кандидате из структуры JSON
        
        Returns:
            Словарь с информацией о кандидате:
            {
                "id": str,  # Идентификатор кандидата
                "filename": str,  # Имя исходного файла
                "file_type": str,  # Тип файла
                "parsed_at": str,  # Время парсинга
                "source_content_len": int  # Длина исходного контента
            }
        """
        try:
            candidate_meta = self.results["input"]["candidate_meta"]
            # Извлекаем ID из имени файла (без расширения)
            filename = candidate_meta["filename"]
            candidate_id = filename.split('.')[0]
            
            self.logger.debug(f"Извлечена информация о кандидате: ID={candidate_id}, файл={filename}")
            return {
                "id": candidate_id,
                "filename": filename,
                "file_type": candidate_meta["file_type"],
                "parsed_at": candidate_meta["parsed_at"],
                "source_content_len": candidate_meta["source_content_len"]
            }
        except Exception as e:
            self.logger.warning(f"Не удалось извлечь информацию о кандидате: {str(e)}")
            return {
                "id": "unknown",
                "filename": "unknown",
                "file_type": "unknown",
                "parsed_at": datetime.now().isoformat(),
                "source_content_len": 0
            }

    def _load_json(self, path: str) -> dict:
        """
        Загружает JSON-файл с обработкой ошибок
        
        Args:
            path: Путь к JSON-файлу
            
        Returns:
            Содержимое JSON-файла как словарь
            
        Raises:
            Exception: При ошибке загрузки JSON
        """
        try:
            self.logger.debug(f"Загрузка JSON: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            self.logger.error(f"Ошибка загрузки JSON {path}: {str(e)}", exc_info=True)
            raise

    def analyze(
        self, 
        metrics_output_path: Optional[str] = None,
        hr_report_path: Optional[str] = None,
        candidate_feedback_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Анализирует результаты и генерирует отчёты
        
        Args:
            metrics_output_path: Путь для сохранения метрик (если None - не сохранять)
            hr_report_path: Путь для сохранения отчёта HR
            candidate_feedback_path: Путь для сохранения фидбека кандидата
            
        Returns:
            Словарь с результатами анализа и путями к сохранённым файлам:
            {
                "hr_reports": List[str],  # Список отчетов для HR
                "candidate_feedback": List[str],  # Список фидбеков для кандидата
                "metrics": Dict,  # Собранные метрики качества
                "metrics_file": Optional[str],  # Путь к файлу метрик
                "hr_report_file": Optional[str],  # Путь к отчету HR
                "candidate_feedback_file": Optional[str]  # Путь к фидбеку кандидата
            }
        """
        self.logger.info("=== Начало анализа результатов ===")
        
        hr_reports: List[str] = []
        candidate_feedback: List[str] = []

        counted_scores: List[float] = []
        
        for question in self.results["results"]:
            qid = str(question.get("Номер вопроса", ""))
            self.logger.info(f"Анализ вопроса {qid}")
            
            # Проверяем, есть ли ответ кандидата
            has_answer = bool((question.get("Ответ кандидата") or "").strip())
            
            if not has_answer:
                self.logger.info(f"Пропуск вопроса {qid}: у кандидата нет ответа")
                self.metrics["skipped_questions"] += 1
                
                # Генерируем отчеты для вопроса без ответа
                hr_reports.append(self._generate_hr_comment_for_skipped(qid, question))
                candidate_feedback.append(self._generate_candidate_comment_for_skipped(qid, question))
                continue
            
            # Анализируем вопрос с ответом
            self.metrics["answered_questions"] += 1
            analysis = self._analyze_question(question, qid)
            self._collect_metrics(qid, analysis, question)
            
            hr_reports.append(self._generate_hr_comment(analysis))
            candidate_feedback.append(self._generate_candidate_comment(analysis))

            # Сбор финальных баллов для средней оценки работы (только вопросы 1–3)
            if qid.isdigit() and int(qid) <= 3:
                fs = analysis.get("final_score")
                if fs is not None:
                    counted_scores.append(float(fs))

        # Итоговая оценка работы (среднее по вопросам 1–3)
        overall = round(sum(counted_scores) / len(counted_scores), 2) if counted_scores else None
        overall_line = (
            f"Итоговая оценка работы: {overall:.2f} (среднее по вопросам 1–3)"
            if overall is not None
            else "Итоговая оценка работы: нет данных (не удалось посчитать среднее по вопросам 1–3)"
        )
 
        candidate_feedback.append(overall_line)
        hr_reports.append(overall_line)
        
        # Сохранение метрик
        metrics_file = None
        if metrics_output_path:
            metrics_file = self.save_metrics(metrics_output_path)
        
        # Сохранение отчётов
        hr_file = None
        if hr_report_path:
            hr_file = self._save_report(hr_report_path, hr_reports, "HR")
        
        candidate_file = None
        if candidate_feedback_path:
            candidate_file = self._save_report(candidate_feedback_path, candidate_feedback, "кандидата")
        
        self.logger.info("=== Анализ завершён успешно ===")
        return {
            "hr_reports": hr_reports,
            "candidate_feedback": candidate_feedback,
            "metrics": self.metrics,
            "metrics_file": metrics_file,
            "hr_report_file": hr_file,
            "candidate_feedback_file": candidate_file
        }

    def _analyze_question(self, question: dict, qid: str) -> dict:
        """
        Собирает данные для анализа одного вопроса с ответом
        
        Args:
            question: Данные вопроса из JSON-отчета
            qid: Номер вопроса
            
        Returns:
            Структурированные данные для анализа вопроса
        """
        self.logger.debug(f"Анализ вопроса {qid} (с ответом)")
        
        # 1. Проверка косинусного балла
        cosine_val = None
        if question["Эталон выбран"] == "ai":
            cosine_val = question["Cosine AI"]
        elif question["Эталон выбран"] == "hr":
            cosine_val = question["Cosine HR"]
        
        expected_cosine_score = None
        cosine_score_match = None
        
        if cosine_val is not None:
            expected_cosine_score = self._calculate_expected_cosine_score(cosine_val)
            cosine_score = question["Cosine (1..10 base)"]
            cosine_score_match = abs(expected_cosine_score - cosine_score) < 0.1
            
            if not cosine_score_match:
                self.logger.warning(
                    f"Расхождение в косинусном балле для вопроса {qid}: "
                    f"ожидаемо {expected_cosine_score:.1f}, получено {cosine_score:.1f}"
                )

        # 2. Проверка критериев
        criteria_details = self._verify_criteria(
            qid, 
            question["Ответ кандидата"],
            question["Criteria pack"]["criteria_details"]
        )
        
        # 3. Проверка гибридного балла
        combined_match = None
        if cosine_val is not None and question["Cosine (1..10 base)"] is not None:
            combined_score = 0.7 * question["Cosine (1..10 base)"] + 0.3 * question["Criteria (1..10)"]
            system_combined = question["Combined (0.7*cosine + 0.3*criteria) before penalties"]
            combined_match = abs(combined_score - system_combined) < 0.01
            
            if not combined_match:
                self.logger.warning(
                    f"Расхождение в гибридном балле для вопроса {qid}: "
                    f"расчёт {combined_score:.2f}, система {system_combined:.2f}"
                )

        # 4. Проверка штрафа за длину
        length_data = question["Length vs AI etalon"]
        expected_delta = None
        length_match = None
        
        if length_data["ai_etalon_len"] > 0:  # Проверяем, что эталон существует
            expected_delta = self._calculate_length_penalty(
                length_data["cand_len"],
                length_data["ai_etalon_len"]
            )
            length_match = abs(expected_delta - length_data["delta_score"]) < 0.01
            
            if not length_match:
                self.logger.warning(
                    f"Расхождение в штрафе за длину для вопроса {qid}: "
                    f"ожидаемо {expected_delta:.2f}, система {length_data['delta_score']:.2f}"
                )

        return {
            "qid": qid,
            "has_candidate_answer": True,
            "cosine_val": cosine_val,
            "expected_cosine_score": expected_cosine_score,
            "cosine_score": question["Cosine (1..10 base)"],
            "cosine_score_match": cosine_score_match,
            "criteria_details": criteria_details,
            "combined_match": combined_match,
            "length_match": length_match,
            "length_data": length_data,
            "final_score": question["Оценка (final)"],
            "comment": question["Комментарий"],
            "candidate_answer": question["Ответ кандидата"],
            "hr_etalon": self.hr_etalons.get(qid, ""),
            "ai_etalon": self.ai_etalons.get(qid, ""),
        }


    def _calculate_expected_cosine_score(self, cosine: float) -> float:
        """
        Вычисляет ожидаемый балл, полностью повторяя логику AnswerEvaluator.cosine_to_score_linear()
    
        Args:
            cosine: Значение косинусного сходства
    
        Returns:
            Ожидаемый балл в диапазоне 1-10 (округлённый до 1 знака после запятой)
        """
        lo = self.cosine_lo
        hi = self.cosine_hi
    
        # Обработка случая, когда hi <= lo (аналогично AnswerEvaluator)
        if hi <= lo:
            lo, hi = min(lo, hi), max(lo, hi) + 1e-6
    
        # Шаг 1: вычисляем нормализованное значение x в диапазоне [0, 1]
        x = (cosine - lo) / (hi - lo)
    
        # Шаг 2: маппинг в диапазон [0..10] с обрезкой значений вне [0, 1]
        score_0_10 = 10.0 * float(np.clip(x, 0.0, 1.0))
    
        # Шаг 3: обрезка результата в диапазон [1..10]
        score_1_10 = float(np.clip(score_0_10, 1.0, 10.0))
    
        # Шаг 4: округление до 1 знака после запятой
        return round(score_1_10, 1)


    def _calculate_length_penalty(self, cand_len: int, ai_len: int, smoothing: int = 30) -> float:
        """
        Вычисляет ожидаемый штраф за длину
        
        Args:
            cand_len: Длина ответа кандидата (в символах)
            ai_len: Длина AI-эталона (в символах)
            smoothing: Параметр сглаживания (по умолчанию 30)
            
        Returns:
            Ожидаемый штраф/бонус в диапазоне [-1.5, 0.5]
        """
        if ai_len == 0:
            return 0.0
            
        ratio = (cand_len + smoothing) / (ai_len + smoothing)
        if ratio >= 1.0:
            return min(0.5, (ratio - 1.0) * 0.5)  # Бонус
        else:
            return max(-1.5, -1.5 * (1.0 - ratio))  # Штраф

    def _verify_criteria(self, qid: str, candidate_answer: str, system_criteria: list) -> List[Dict]:
        """
        Проверяет корректность определения критериев
        
        Args:
            qid: Номер вопроса
            candidate_answer: Ответ кандидата
            system_criteria: Критерии из системы оценки
            
        Returns:
            Список результатов проверки каждого критерия
        """
        results = []
        criteria_list = self.criteria.get(f"criteria_q{qid}", [])
        
        if not criteria_list:
            self.logger.warning(f"Не найдены критерии для вопроса {qid}")
            return results
            
        # Создаем словарь критериев для поиска по имени
        criteria_dict = {criterion['name']: criterion for criterion in criteria_list}
        
        for system_criterion in system_criteria:
            name = system_criterion["name"]
            # Получаем критерий по имени из нашего списка
            criterion = criteria_dict.get(name)
            
            if not criterion:
                self.logger.warning(f"Не найден критерий '{name}' для вопроса {qid}")
                continue
                
            expected_passed = self._check_criterion_match(candidate_answer, criterion)
            actual_passed = system_criterion["passed"]
            
            results.append({
                "name": name,
                "expected_passed": expected_passed,
                "actual_passed": actual_passed,
                "match": expected_passed == actual_passed,
                "keywords_found": system_criterion.get("matched_keywords", []),
            })
        return results

    def _check_criterion_match(self, answer: str, criterion: dict) -> bool:
        """
        Проверяет, выполняется ли критерий в ответе кандидата
        
        Args:
            answer: Ответ кандидата
            criterion: Описание критерия
            
        Returns:
            Выполняется ли критерий
        """
        # Если ответ пустой, критерий не может быть выполнен (кроме инвертированных)
        if not answer.strip():
            # Определяем инвертированный критерий по названию
            is_inverted = "отсутствие" in criterion['name'].lower() or "нет" in criterion['name'].lower()
            return is_inverted
            
        answer_lower = answer.lower()
        keywords = [kw.lower() for kw in criterion["keywords"]]
        
        # Поиск ключевых слов
        matched = any(
            re.search(rf"\b{re.escape(kw)}\b", answer_lower)
            for kw in keywords
        )
        
        # Определяем инвертированный критерий по названию
        is_inverted = "отсутствие" in criterion['name'].lower() or "нет" in criterion['name'].lower()
        
        # Инвертированные критерии (например, "Отсутствие ошибок")
        return not matched if is_inverted else matched

    def _collect_metrics(self, qid: str, analysis: dict, question: dict):
        """
        Собирает метрики качества анализа
        
        Args:
            qid: Номер вопроса
            analysis: Результаты анализа вопроса
            question: Данные вопроса из отчета
        """
        errors = []
        
        # 1. Ошибки косинусного балла
        if analysis["cosine_score_match"] is False:
            self.metrics["errors"]["cosine_score"] += 1
            errors.append("cosine_score")
        
        # 2. Ошибки критериев
        criteria_errors = [c for c in analysis["criteria_details"] if not c["match"]]
        if criteria_errors:
            self.metrics["errors"]["criteria"] += 1
            errors.append("criteria")
        
        # 3. Ошибки гибридного балла
        if analysis["combined_match"] is False:
            self.metrics["errors"]["combined_score"] += 1
            errors.append("combined_score")
        
        # 4. Ошибки штрафа за длину
        if analysis["length_match"] is False:
            self.metrics["errors"]["length_penalty"] += 1
            errors.append("length_penalty")
        
        # 5. Проверка финальной оценки
        # В данном случае финальная оценка уже включает все штрафы, поэтому проверяем напрямую
        if errors:
            self.metrics["detailed_errors"].append({
                "question": qid,
                "errors": errors,
                "system_final_score": analysis["final_score"]
            })
            self.logger.info(f"Обнаружены ошибки в вопросе {qid}: {', '.join(errors)}")

    def save_metrics(self, output_path: str) -> str:
        """
        Сохраняет метрики качества в JSON-файл
        
        Args:
            output_path: Путь для сохранения метрик
            
        Returns:
            Путь к сохраненному файлу
            
        Raises:
            Exception: При ошибке сохранения
        """
        try:
            # Добавляем accuracy в метрики (только по обработанным вопросам)
            total = max(1, self.metrics["answered_questions"])
            accuracy = {}
            for key in self.metrics["errors"]:
                correct = total - self.metrics["errors"][key]
                accuracy[key] = round((correct / total) * 100, 2)
            
            metrics_to_save = {
                **self.metrics,
                "accuracy": accuracy
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(metrics_to_save, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"Метрики качества сохранены в: {output_path}")
            self.logger.info(f"Точность системы: {accuracy['cosine_score']:.1f}% (косинус), "
                             f"{accuracy['criteria']:.1f}% (критерии)")
            
            return output_path
            
        except Exception as e:
            self.logger.error(f"Ошибка сохранения метрик: {str(e)}", exc_info=True)
            raise

    def _save_report(self, output_path: str, content: List[str], report_type: str) -> str:
        """
        Сохраняет отчёт в файл
        
        Args:
            output_path: Путь для сохранения отчета
            content: Содержимое отчета (по одному элементу на вопрос)
            report_type: Тип отчета ("HR" или "кандидата")
            
        Returns:
            Путь к сохраненному файлу
            
        Raises:
            Exception: При ошибке сохранения
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"=== ОТЧЁТ ДЛЯ {report_type.upper()} ===\n")
                f.write(f"Дата анализа: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Кандидат: {self.candidate_info['id']} (файл: {self.candidate_info['filename']})\n")
                f.write(f"Тип файла: {self.candidate_info['file_type']}\n\n")
                
                # Добавляем предупреждения из исходного JSON
                if self.results.get("warnings"):
                    f.write("=== ПРЕДУПРЕЖДЕНИЯ ===\n")
                    for warning in self.results["warnings"]:
                        f.write(f"• {warning}\n")
                    f.write("\n")
                
                block_idx = 0
                for item in content:
                    text = (item or "").strip()
                    if not text:
                        continue  # НЕ создаём пустые "вопросы/блоки"

                    block_idx += 1

                    f.write(f"{'='*50}\n")
                    f.write(text + "\n\n")
                
            
            self.logger.info(f"Отчёт {report_type} сохранён в: {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Ошибка сохранения отчёта {report_type}: {str(e)}", exc_info=True)
            raise

    def _generate_hr_comment(self, analysis: dict) -> str:
        """
        Генерирует подробный комментарий для HR, включая объяснение расчёта оценки
        (cosine -> criteria -> combined -> length delta -> final).
        """
        qid = str(analysis.get("qid", ""))
        qid_int = int(qid) if qid.isdigit() else None

        is_counted = (qid_int is not None) and (qid_int <= 3)
        header = f"Вопрос {qid}" + ("" if is_counted else " (справочно, не учитывается в итоговой оценке)")
        comment = header + "\n"
        
        # Берём исходную запись вопроса из results (чтобы не зависеть от того,
        # какие поля вы прокинули/не прокинули в analysis)
        try:
            q_index = int(qid) - 1
            q_row = self.results["results"][q_index]
        except Exception:
            q_row = None

        # 1) Информация о семантическом сходстве и выбранном эталоне
        if analysis.get("cosine_val") is not None:
            chosen = q_row.get("Эталон выбран") if isinstance(q_row, dict) else None
            etalon_type = "HR" if chosen == "hr" else ("AI" if chosen == "ai" else "неизвестно")
            comment += f"Семантическое сходство: выбран {etalon_type}-эталон ({analysis['cosine_val']:.4f})\n"
        else:
            comment += "Семантическое сходство: не рассчитано (нет эталона)\n"

        # 2) Информация о критериях
        criteria_details = analysis.get("criteria_details") or []

        passed_criteria = [c["name"] for c in criteria_details if c.get("actual_passed")]
        failed_criteria = [c["name"] for c in criteria_details if not c.get("actual_passed")]

        comment += f"Критерии: выполнено {len(passed_criteria)} из {len(criteria_details)}\n"

        if passed_criteria:
            comment += "  - Выполненные: " + ", ".join(passed_criteria[:3])
            if len(passed_criteria) > 3:
                comment += f" (+{len(passed_criteria) - 3} других)"
            comment += "\n"

        if failed_criteria:
            comment += "  - Не выполненные: " + ", ".join(failed_criteria[:3])
            if len(failed_criteria) > 3:
                comment += f" (+{len(failed_criteria) - 3} других)"
            comment += "\n"

        # 3) Объяснение расчёта оценки (как рассчитана оценка системой)
        comment += "Как рассчитана оценка:\n"

        # Базовый балл по косинусу
        cosine_score = None
        if isinstance(q_row, dict):
            cosine_score = q_row.get("Cosine (1..10 base)")
        if cosine_score is not None:
            comment += f"  - Семантическое сходство с эталоном (1..10): {float(cosine_score):.1f}\n"
        else:
            comment += "  - Семантическое сходство (1..10): не рассчитано\n"

        # Балл по критериям
        criteria_score = None
        if isinstance(q_row, dict):
            criteria_score = q_row.get("Criteria (1..10)")
        if criteria_score is not None:
            comment += f"  - Выполнение критериев (1..10): {float(criteria_score):.1f}\n"
        else:
            comment += "  - Выполнение критериев (1..10): не применялось/нет данных\n"

        # Комбинированный балл до штрафов
        combined_field = "Combined (0.7*cosine + 0.3*criteria) before penalties"
        combined_val = None
        if isinstance(q_row, dict):
            combined_val = q_row.get(combined_field)
        if combined_val is not None:
            comment += f"  - Взвешенный балл до штрафов (70% cosine + 30% criteria): {float(combined_val):.2f}\n"
        else:
            comment += "  - Взвешенный балл до штрафов: нет данных\n"

        # Штраф/бонус за длину (относительно AI-эталона)
        length_data = analysis.get("length_data") or (q_row.get("Length vs AI etalon") if isinstance(q_row, dict) else None)
        if isinstance(length_data, dict):
            delta = float(length_data.get("delta_score") or 0.0)
            if delta < 0:
                comment += f"  - Штраф за длину (короче AI-эталона): {delta:.2f}\n"
            elif delta > 0:
                comment += f"  - Бонус за длину (длиннее AI-эталона): +{delta:.2f}\n"
            else:
                comment += "  - Поправка за длину: 0.00\n"
        else:
            comment += "  - Поправка за длину: нет данных\n"

        # Финальная оценка
        if analysis.get("final_score") is not None:
            comment += f"  - Итоговая оценка: {float(analysis['final_score']):.1f}\n"
        else:
            comment += "  - Итоговая оценка: нет данных\n"

        # 4) Краткое резюме (комментарий системы)
        comment += "\nРезультат системы:\n"
        comment += f"{analysis.get('comment', '')}\n"

        # 5) Проверка на ошибки расчётов (свод)
        error_count = sum([
            analysis.get("cosine_score_match") is False,
            any(not c.get("match", True) for c in criteria_details),
            analysis.get("combined_match") is False,
            analysis.get("length_match") is False,
        ])

        if error_count > 0:
            comment += f"\nВывод: обнаружено {error_count} расхождений/ошибок в расчётах. Оценка требует перепроверки.\n"
        else:
            comment += "\nВывод: оценка корректна.\n"
            
        return comment.strip()

    def _generate_hr_comment_for_skipped(self, qid: str, question: dict) -> str:
        """
        Генерирует комментарий для HR для пропущенного вопроса
        
        Args:
            qid: Номер вопроса
            question: Данные вопроса из отчета
            
        Returns:
            Комментарий для HR
        """
        comment = f"Вопрос {qid}\n"
        comment += "• Предупреждение: у кандидата нет ответа\n"
        comment += "• Система не может оценить ответ\n"
        
        # Проверяем, есть ли предупреждение для этого вопроса
        warning_found = False
        for warning in self.results.get("warnings", []):
            if f"Вопрос {qid}:" in warning:
                comment += f"• {warning}\n"
                warning_found = True
        
        if not warning_found:
            comment += "Отсутствует предупреждение в исходных данных\n"
        
        comment += "Вывод: вопрос пропущен из-за отсутствия ответа кандидата.\n"
        
        return comment.strip()

    def _generate_candidate_comment(self, analysis: dict) -> str:
        """
        Генерирует фидбек для кандидата (по одному вопросу) в формате:

        Вопрос N:
        Критерии: выполнено X из Y
          - Выполненные: ...
          - Не выполненные: ...
        Оценка: Z балла
        Комментарий:
        ...

        Если N > 3, то вопрос помечается как справочный и не учитывается в итоговой оценке работы.
        """
        qid = str(analysis.get("qid", ""))
        qid_int = int(qid) if qid.isdigit() else None

        # Правило: учитываем в итоговой оценке только первые 3 вопроса
        is_counted = (qid_int is not None) and (qid_int <= 3)
        header = f"Вопрос {qid}" + (":" if is_counted else " (справочно, не учитывается в итоговой оценке):")

        lines: List[str] = [header]

        criteria_details = analysis.get("criteria_details") or []
        passed = [c.get("name", "") for c in criteria_details if c.get("actual_passed") is True]
        failed = [c.get("name", "") for c in criteria_details if c.get("actual_passed") is False]

        lines.append(f"Критерии: выполнено {len(passed)} из {len(criteria_details)}")

        if passed:
            s = "  - Выполненные: " + ", ".join(passed[:6])
            if len(passed) > 6:
                s += f" (+{len(passed) - 6} других)"
            lines.append(s)

        if failed:
            s = "  - Не выполненные: " + ", ".join(failed[:6])
            if len(failed) > 6:
                s += f" (+{len(failed) - 6} других)"
            lines.append(s)

        final_score = analysis.get("final_score")
        if final_score is not None:
            lines.append(f"Оценка: {float(final_score):.1f} балла")
        else:
            lines.append("Оценка: нет данных")

        lines.append("Комментарий:")
        lines.append(str(analysis.get("comment", "")).strip())

        return "\n".join(lines).strip()


    def _generate_candidate_comment_for_skipped(self, qid: str, question: dict) -> str:
        """
        Генерирует фидбек для кандидата для пропущенного вопроса
        
        Args:
            qid: Номер вопроса
            question: Данные вопроса из отчета
            
        Returns:
            Фидбек для кандидата
        """
        comment = f"Вопрос {qid}:\n"
        comment += "На этот вопрос вы не дали ответа\n"
        comment += "\nВаш результат:\n"
        comment += question["Комментарий"]
        
        return comment.strip()
    
# # Загрузка эталонов
# hr_etalons = json.load(open("test/etalon_hr.json", encoding="utf-8"))
# ai_etalons = json.load(open("test/etalon_ai.json", encoding="utf-8"))

# # Критерии
# criteria = {
#     "criteria_q1": [
#     {
#         'name': 'Дополнительные поля',
#         'keywords': [
#             'добавить поле', 'новое поле', 'расширить',
#             'date_of_birth', 'дата рождения', 'email', 'телефон', 'is_active',
#             'контактная информация', 'номер телефона', 'мессенджеры',
#             'статус аккаунта', 'язык интерфейса', 'флаги настроек',
#             'статус', 'активен', 'active', 'удален', 'deleted',
#             'время регистрации', 'timestamp', 'default',
#             'phone', 'birth_date', 'gdpr_consent', 'updated_at', 'deleted_at'
#         ]
#     },
#     {
#         'name': 'Первичный/внешний ключи',
#         'keywords': [
#             'первичный ключ', 'primary key', 'внешний ключ', 'foreign key',
#             'уникальность', 'unique', 'client_id', 'city_id',
#             'not null', 'обязательный', 'constraint', 'ограничение',
#             'ссылочная целостность', 'доменная целостность'
#         ]
#     },
#     {
#         'name': 'Типы данных',
#         'keywords': [
#             'тип данных', 'int', 'bigint', 'number', 'заменить', 'client_id',
#             'вычислять через дату рождения', 'birth_date', 'возраст', 'дата рождения',
#             'хранить', 'изменить', 'рекомендовать'
#         ]
#     },
#     {
#         'name': 'Нормализация',
#         'keywords': [
#             'нормализация', 'вынести', 'отдельная таблица', 'справочник',
#             'боковая таблица', 'зависимая таблица', 'метаданные',
#             'время сессии', 'дата последнего подключения',
#             '3nf', 'третья нормальная форма', 'избыточно',
#             'целостность', 'индекс', 'check'
#         ]
#     },
#     {
#         'name': 'Историчность',
#         'keywords': [
#             'историчность', 'история', 'дата изменения', 'версия',
#             'valid_from', 'valid_to'
#         ]
#     }
# ],
#     "criteria_q2": [
#     {
#         'name': 'Понимание проблемы отчетности',
#         'keywords': [
#             'не построить отчетность', 'не хватает истории', 'цена меняется',
#             'историческое хранение', 'переработать', 'дополнить боковыми таблицами',
#             ' отдельную таблицу',  'создание отдельной таблицы','финансовой отчетности', 
#             'нужна переработка','изменение цен', 'динамика цен', 'акции', 'скидки',
#             'сезонные', 'повышение', 'понижение',
#             'отчетность', 'финансовая отчетность', 'аналитика',
#             'теряется история', 'только текущая цена', 'не сохраняет',
#             'нельзя отследить', 'непригодна для аналитики'
#         ]
#     },
#     {
#         'name': 'Доработка под историчность',
#         'keywords': [
#             'историчность', 'таблица цен', 'price_history', 'scd',
#             'медленно меняющиеся', 'история изменений', 'scd2', 'даты актуальности',
#             'историчность цен', 'привести к scd2', 'scd4',
#             'item_prices', 'cost_history',
#             'valid_from', 'valid_to', 'start_date', 'end_date', 'date_from', 'date_to',
#             'период действия', 'актуальна', 'текущая цена'
#         ]
#     },
#     {
#         'name': 'Нормализация и 3НФ',
#         'keywords': [
#             'нормализация', '3нф', '3НФ','третья нормальная форма', 'отдельная таблица',
#             'звездно-снежинковая схема', 'декомпозиция', 'справочник категорий',
#             'отдельная таблица поставщиков', 'вынести item_name', 'item_desc', 'item_vendor',
#             'поставщик', 'vendor', 'категория', 'category',
#             'валюта', 'currency', 'декомпозировать',
#             'item_name', 'item_desc', 'item_vendor'
#         ]
#     },
#     {
#         'name': 'Внешние/первичные ключи',
#         'keywords': [
#             'внешний ключ', 'foreign key', 'первичный ключ', 'primary key',
#             'ссылка', 'id валюты', 'id поставщика', 'ссылка на валюту'
#         ]
#     },
#     {
#         'name': 'Агрегаты для отчетности',
#         'keywords': [
#             'агрегаты', 'материализованное представление', 'витрина',
#             'отдельные объекты', 'средневзвешенная', 'агрегация',
#             'вычислять как средневзвешенную'
#         ]
#     }
# ],
#     "criteria_q3": [
#     {'name': 'Алиасы атрибутов', 'keywords': ['алиас', 'псевдоним', 'ambiguous', 'отсутствие алиасов']},
#     {'name': 'Избыточные атрибуты', 'keywords': ['избыточные атрибуты', 'не требуется id', 'лишние поля', 'не требуется выводить ID отдела и сумму зарплат']},
#     {'name': 'Явный JOIN', 'keywords': ['явный join', 'join', 'inner join', 'вместо неявного', 'неявный джоин', 'устаревший синтаксис']},
#     {'name': 'Название таблицы EMPLOYEE', 'keywords': ['employee', 'employees', 'неправильное название', 'таблица EMPLOYEE указана неверно']},
#     {'name': 'Сравнение с NULL', 'keywords': ['is null', 'manager_id is null', '= null ошибка']},
#     {'name': 'Подзапрос и IN', 'keywords': ['in', 'подзапрос вернет много', 'дедубликация', 'подзапрос вернет более одного значения', 'вернет несколько значений']},
#     {'name': 'Регистр города', 'keywords': ['регистр', 'upper', 'lower', 'like', 'принудительно привести к верхнему регистру', 'использовать like']},
#     {'name': 'HAVING', 'keywords': ['having', 'агрегация в where', 'агрегатная функция', 'sum']},
#     {'name': 'Условие "более"', 'keywords': ['более', '>=', 'строго больше']},
#     {'name': 'GROUP BY', 'keywords': ['group by', 'department_name', 'departments.id', 'атрибутивный состав в группировке не соответствует', 'не все поля', 'отсутствует']}
# ],
#     "criteria_q4": [
#     {
#         'name': 'Скрытое условие',
#         'keywords': [
#             'стена', 'к стене', 'угол','в угол', 'другая комната','в другой комнате',
#             'вплотную', 'препятствие', 'мебель', 'положили вплотную', 'рядом со стеной',
#             'под шкаф', 'под стол', 'под комод', 'закатился', 'укатился'
#             'не в той комнате', 'доступа нет', 'закрыта'
#         ]
#     },
#     {
#         'name': 'Конкретная причина',
#         'keywords': [
#             'нет места', 'не разбежаться', 'не приземлиться', 'блокирует',
#             'проходить сквозь', 'вплотную к стене', 'стена мешает',
#             'не могу прыгать', 'низкий потолок', 'нет смысла', 'незачем', 'перешагнуть'
#         ]
#     },
#     {
#         'name': 'Логическая обоснованность',
#         'keywords': ['потому что', 'так как', 'следовательно', 'поэтому', 
#             'в таком случае', 'из-за того что', 'тогда']
#     },
#     {
#         'name': 'Отсутствие ошибок',
#         'keywords': ['нельзя вообще', 'физически невозможно']   # инвертированный критерий
#     }
# ]
# }

# # Инициализация анализатора
# analyzer = EvaluationAnalyzer(
#     results_path="eval_result_parser/eval_5.json",
#     hr_etalons=hr_etalons,
#     ai_etalons=ai_etalons,
#     criteria=criteria,
#     log_file="logs/evaluation_5.log",
#     log_level=logging.INFO
# )

# # Запуск анализа
# results = analyzer.analyze(
#     metrics_output_path="metrics/5_metrics.json",
#     hr_report_path="reports/hr_report_5.txt",
#     candidate_feedback_path="reports/candidate_feedback_5.txt"
# )
