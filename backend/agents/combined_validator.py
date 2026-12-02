from contextlib import closing

from backend.db import get_connection, get_schema
from backend.agents.validator import SQLValidatorAgent
from backend.agents.semantic_validator import SemanticValidatorAgent
from backend.agents.validation_decision import ValidationDecision

from backend.llm_errors import LLMError


class CombinedValidatorAgent:

    def __init__(self):
        self.rule_validator = SQLValidatorAgent()
        self.semantic_validator = SemanticValidatorAgent()

    def get_relationships(self):
        relationships = []

        with closing(get_connection()) as connection:
            tables = connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table'"
            ).fetchall()

            for row in tables:
                table = row["name"]
                escaped = table.replace('"', '""')

                foreign_keys = connection.execute(
                    f'PRAGMA foreign_key_list("{escaped}")'
                ).fetchall()

                for fk in foreign_keys:
                    relationships.append({
                        "from_table": table,
                        "from_column": fk["from"],
                        "to_table": fk["table"],
                        "to_column": fk["to"],
                        "relationship_id": fk["id"],
                        "sequence": fk["seq"],
                    })

        return relationships

    def validate(
        self,
        sql: str,
        question: str = "",
        plan: dict | None = None,
        previous_error: str | None = None,
    ) -> dict:

        plan = plan or {}

        validation = self.rule_validator.validate(
            sql=sql,
            question=question,
            plan=plan,
        )

        if not validation["valid"]:
            decision = ValidationDecision(
                decision="revise_sql",
                reason="Kural tabanli SQL dogrulamasi basarisiz.",
                next_action="generate",
                feedback=str(
                    validation.get("error")
                    or "SQL sorgusu duzeltilmeli."
                )[:2000],
            )

            return {
                **validation,
                "rule_valid": False,
                "semantic_checked": False,
                **decision.model_dump(),
            }

        try:
            decision = self.semantic_validator.evaluate(
                question=question,
                sql=validation["sql"],
                plan=plan,
                schema=get_schema(),
                relationships=self.get_relationships(),
                query_result=validation["result"],
                previous_error=previous_error,
            )

        except LLMError:
            raise

        except Exception:
            decision = ValidationDecision(
                decision="uncertain",
                reason="Anlamsal dogrulama tamamlanamadi.",
                next_action="failure",
                feedback="Dogrulama altyapisi kontrol edilmeli.",
            )

        accepted = decision.decision == "accept"

        return {
            **validation,
            "valid": accepted,
            "rule_valid": True,
            "semantic_checked": True,
            "error": (
                None if accepted
                else decision.feedback
            ),
            **decision.model_dump(),
        }
