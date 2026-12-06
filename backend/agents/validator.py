import sqlglot
from sqlglot import exp

from backend.sql_executor import execute_sql, SQLExecutionError
from backend.sql_security import validate_sql, SQLSecurityError


class SQLValidatorAgent:
    def validate(
        self,
        sql: str,
        question: str = "",
        plan: dict | None = None,
    ) -> dict:
        try:
            safe_sql = validate_sql(sql)

            self._validate_semantics(
                safe_sql,
                question,
                plan or {},
            )

            result = execute_sql(safe_sql)

            return {
                "valid": True,
                "sql": safe_sql,
                "error": None,
                "result": result,
            }

        except (SQLSecurityError, SQLExecutionError, ValueError) as error:
            return {
                "valid": False,
                "sql": sql,
                "error": str(error),
                "result": None,
            }

    def _validate_semantics(
        self,
        sql: str,
        question: str,
        plan: dict,
    ) -> None:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError as error:
            raise ValueError(
                f"Anlamsal kontrol için SQL ayrıştırılamadı: {error}"
            ) from error

        actual_tables = {
            table.name.lower()
            for table in tree.find_all(exp.Table)
        }

        required_tables = {
            str(table).lower()
            for table in plan.get("required_tables", [])
        }

        missing_tables = required_tables - actual_tables

        if missing_tables:
            raise ValueError(
                "SQL, Planner tarafından gerekli görülen tabloları "
                f"kullanmıyor: {', '.join(sorted(missing_tables))}"
            )

        operations = {
            str(operation).upper()
            for operation in plan.get("required_operations", [])
        }

        if "JOIN" in operations and not list(tree.find_all(exp.Join)):
            raise ValueError(
                "Planner JOIN istedi ancak SQL sorgusunda JOIN bulunamadı."
            )

        if "GROUP BY" in operations and tree.args.get("group") is None:
            raise ValueError(
                "Planner GROUP BY istedi ancak SQL sorgusunda GROUP BY bulunamadı."
            )

        aggregate_operations = {
            "SUM": exp.Sum,
            "AVG": exp.Avg,
            "COUNT": exp.Count,
            "MIN": exp.Min,
            "MAX": exp.Max,
        }

        for operation, expression_type in aggregate_operations.items():
            if operation in operations:
                if not list(tree.find_all(expression_type)):
                    raise ValueError(
                        f"Planner {operation} istedi ancak "
                        f"SQL sorgusunda {operation} bulunamadı."
                    )

        if "ORDER BY" in operations and tree.args.get("order") is None:
            raise ValueError(
                "Planner ORDER BY istedi ancak SQL sorgusunda ORDER BY bulunamadı."
            )

        self._validate_question_aggregation(tree, question)
        self._validate_explicit_unfiltered_count(
            tree, question, plan
        )

        self._validate_joins(tree)
        self._validate_filters(tree, plan.get("filters", []))
        self._validate_limit(tree, plan.get('limit'))




    # REVISION_V2_UNFILTERED_COUNT

    def _validate_explicit_unfiltered_count(
        self,
        tree,
        question,
        plan,
    ):

        import unicodedata

        normalized = unicodedata.normalize(
            "NFKC", question
        ).casefold()

        phrases = (
            "tüm siparişleri say",
            "bütün siparişleri say",
            "count all orders",
            "count every order",
        )

        normalized = normalized.strip().rstrip(
            ".?!"
        ).strip()

        if normalized not in phrases:
            return

        if plan.get("filters"):
            return

        if not isinstance(tree, exp.Select):
            return

        if not list(tree.find_all(exp.Count)):
            return

        if tree.args.get("where") is not None:

            raise ValueError(
                "Tum siparislerin sayilmasi istendi. "
                "Istenmeyen WHERE filtresi mevcut."
            )

    def _validate_question_aggregation(
        self,
        tree: exp.Expression,
        question: str,
    ) -> None:

        from backend.retrieval.text_normalizer import (
            get_unique_tokens,
        )

        tokens = get_unique_tokens(question)

        total_terms = {"toplam", "total", "sum"}
        average_terms = {"ortalama", "average", "avg", "mean"}

        requests_total = bool(tokens & total_terms)
        requests_average = bool(tokens & average_terms)

        has_sum = bool(list(tree.find_all(exp.Sum)))
        has_count = bool(list(tree.find_all(exp.Count)))
        has_avg = bool(list(tree.find_all(exp.Avg)))

        if (
            requests_total
            and not requests_average
            and has_avg
            and not has_sum
            and not has_count
        ):
            raise ValueError(
                "Soru toplam hesaplamasi istiyor ancak "
                "SQL yalnizca AVG hesapliyor."
            )


    def _validate_filters(
        self,
        tree: exp.Expression,
        planned_filters: list,
    ) -> None:
        if not planned_filters:
            return

        where = tree.args.get("where")

        if where is None:
            raise ValueError(
                "Planner filtre istedi ancak WHERE bulunamadi."
            )

        table_aliases = {
            table.alias_or_name.lower(): table.name.lower()
            for table in tree.find_all(exp.Table)
        }

        actual_tables = set(table_aliases.values())

        supported_operators = (
            exp.EQ,
            exp.NEQ,
            exp.GT,
            exp.GTE,
            exp.LT,
            exp.LTE,
            exp.Between,
            exp.In,
        )

        def flatten_conditions(expression):
            if isinstance(expression, exp.Paren):
                yield from flatten_conditions(expression.this)

            elif isinstance(expression, exp.And):
                yield from flatten_conditions(expression.this)
                yield from flatten_conditions(expression.expression)

            else:
                yield expression

        def normalize_column(column):
            if not isinstance(column, exp.Column):

                allowed_types = (
                    exp.Column,
                    exp.Identifier,
                    exp.Literal,
                    exp.Paren,
                    exp.Add,
                    exp.Sub,
                    exp.Mul,
                    exp.Div,
                    exp.Neg,
                    exp.Cast,
                    exp.DataType,
                    exp.TimeToStr,
                    exp.TsOrDsToTimestamp,
                    exp.Date,
                )

                def allowed_filter_node(node):

                    if isinstance(node, exp.Anonymous):

                        return (
                            node.name.upper() == "DATETIME"
                            and len(node.expressions) == 1
                        )

                    return isinstance(
                        node,
                        allowed_types,
                    )

                if not any(
                    isinstance(node, exp.Column)
                    for node in column.walk()
                ):
                    raise ValueError(
                        "Gecersiz filtre sutunu."
                    )

                if any(
                    not allowed_filter_node(node)
                    for node in column.walk()
                ):
                    raise ValueError(
                        "Desteklenmeyen hesaplanmis filtre: "
                        + column.sql(dialect="sqlite")
                    )

                def canonicalize(node):

                    if isinstance(node, exp.Column):

                        table, name = normalize_column(node)

                        return exp.column(
                            name,
                            table=table or None,
                            quoted=True,
                        )

                    if isinstance(node, exp.Paren):

                        return canonicalize(node.this)

                    return node

                normalized = column.copy().transform(
                    canonicalize
                )

                return (
                    "__expression__",
                    normalized.sql(
                        dialect="sqlite",
                        normalize=True,
                    ),
                )

            table_name = column.table.lower()
            column_name = column.name.lower()

            if table_name:
                table_name = table_aliases.get(
                    table_name, table_name
                )
            elif len(actual_tables) == 1:
                table_name = next(iter(actual_tables))

            return table_name, column_name

        def normalize_value(value):

            if isinstance(value, exp.Neg):

                inner = value.this

                if (
                    isinstance(inner, exp.Literal)
                    and not inner.is_string
                    and inner.is_number
                ):
                    return False, "-" + str(inner.this)

                raise ValueError(
                    "Gecersiz negatif filtre degeri."
                )

            if not isinstance(value, exp.Literal):
                raise ValueError(
                    "Desteklenmeyen filtre degeri."
                )

            return value.is_string, value.this

        def condition_signature(condition):

            if isinstance(condition, exp.Not):

                inner = condition.this

                if (
                    isinstance(inner, exp.Is)
                    and isinstance(inner.expression, exp.Null)
                ):

                    table, column = normalize_column(
                        inner.this
                    )

                    return (
                        table,
                        column,
                        "IS_NOT_NULL",
                        (),
                    )

            if (
                isinstance(condition, exp.Is)
                and isinstance(condition.expression, exp.Null)
            ):

                table, column = normalize_column(
                    condition.this
                )

                return (
                    table,
                    column,
                    "IS_NULL",
                    (),
                )

            if not isinstance(condition, supported_operators):
                raise ValueError(
                    "Desteklenmeyen veya karmasik filtre: "
                    + condition.sql(dialect="sqlite")
                )

            table_name, column_name = normalize_column(
                condition.this
            )

            operator = type(condition).__name__

            # REVISION_V3_IN_FILTER
            if isinstance(condition, exp.In):

                if (
                    condition.args.get("query") is not None
                    or condition.args.get("unnest") is not None
                    or condition.args.get("field") is not None
                    or not condition.expressions
                ):
                    raise ValueError(
                        "Desteklenmeyen IN filtresi."
                    )

                values = tuple(sorted({
                    normalize_value(value)
                    for value in condition.expressions
                }))

            elif isinstance(condition, exp.Between):
                values = (
                    normalize_value(condition.args["low"]),
                    normalize_value(condition.args["high"]),
                )
            else:
                values = (
                    normalize_value(condition.expression),
                )

            return (
                table_name,
                column_name,
                operator,
                values,
            )

        actual_conditions = [
            condition_signature(condition)
            for condition in flatten_conditions(where.this)
        ]

        expected_conditions = []

        for planned_filter in planned_filters:
            try:
                expression = sqlglot.parse_one(
                    planned_filter,
                    into=exp.Condition,
                    read="sqlite",
                )
            except sqlglot.errors.ParseError as error:
                raise ValueError(
                    f"Planner filtresi ayrıştırılamadı: {planned_filter}"
                ) from error

            for condition in flatten_conditions(expression):
                expected_conditions.append(
                    condition_signature(condition)
                )

        from collections import Counter

        if Counter(actual_conditions) != Counter(expected_conditions):
            raise ValueError(
                "SQL filtreleri Planner ile uyusmuyor. "
                "Eksik, hatali veya istenmeyen filtre mevcut."
            )


    def _validate_limit(
        self,
        tree: exp.Expression,
        planned_limit,
    ) -> None:
        if planned_limit is None:
            return

        if type(planned_limit) is not int or planned_limit <= 0:
            raise ValueError("Planner LIMIT degeri gecersiz.")

        limit = tree.args.get("limit")

        if limit is None:
            raise ValueError(
                f"SQL sorgusunda LIMIT {planned_limit} eksik."
            )

        value = limit.expression

        if not isinstance(value, exp.Literal) or not value.is_int:
            raise ValueError("SQL LIMIT degeri gecersiz.")

        actual_limit = int(value.this)

        if actual_limit != planned_limit:
            raise ValueError(
                f"LIMIT uyusmazligi: beklenen {planned_limit}, "
                f"bulunan {actual_limit}."
            )


    def _validate_joins(self, tree: exp.Expression) -> None:
        from backend.db import get_connection
        from contextlib import closing
        import sqlite3

        if not list(tree.find_all(exp.Join)):
            return

        relationships = []

        try:
            with closing(get_connection()) as connection:
                tables = connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table'"
                ).fetchall()

                for row in tables:
                    table_name = row["name"]
                    escaped = table_name.replace('"', '""')

                    foreign_keys = connection.execute(
                        f'PRAGMA foreign_key_list("{escaped}")'
                    ).fetchall()

                    groups = {}

                    for fk in foreign_keys:
                        if not fk["to"]:
                            continue

                        groups.setdefault(fk["id"], set()).add(
                            frozenset((
                                (
                                    table_name.lower(),
                                    fk["from"].lower(),
                                ),
                                (
                                    fk["table"].lower(),
                                    fk["to"].lower(),
                                ),
                            ))
                        )

                    relationships.extend(groups.values())

        except sqlite3.Error as error:
            raise ValueError(
                f"JOIN iliskileri okunamadi: {error}"
            ) from error

        def split_and(expression):
            if isinstance(expression, exp.Paren):
                yield from split_and(expression.this)
            elif isinstance(expression, exp.And):
                yield from split_and(expression.this)
                yield from split_and(expression.expression)
            else:
                yield expression

        for select in tree.find_all(exp.Select):
            joins = select.args.get("joins") or []

            if not joins:
                continue

            source = (
                select.args.get("from_")
                or select.args.get("from")
            )

            if source is None or not isinstance(
                source.this, exp.Table
            ):
                raise ValueError(
                    "Karmasik JOIN kaynagi ek inceleme gerektiriyor."
                )

            aliases = {
                source.this.alias_or_name.lower():
                source.this.name.lower()
            }

            for join in joins:
                target = join.this

                if not isinstance(target, exp.Table):
                    raise ValueError(
                        "Karmasik JOIN hedefi ek inceleme gerektiriyor."
                    )

                alias = target.alias_or_name.lower()
                table = target.name.lower()

                if alias in aliases:
                    raise ValueError("Tekrarlanan JOIN alias.")

                on = join.args.get("on")

                if on is None:
                    raise ValueError(
                        "JOIN icin ON iliskisi bulunamadi."
                    )

                scope = {**aliases, alias: table}
                actual_pairs = set()

                for condition in split_and(on):
                    if not isinstance(condition, exp.EQ):
                        raise ValueError(
                            "Desteklenmeyen JOIN kosulu."
                        )

                    left = condition.this
                    right = condition.expression

                    if not (
                        isinstance(left, exp.Column)
                        and isinstance(right, exp.Column)
                    ):
                        raise ValueError(
                            "JOIN iki gecerli sutunu eslestirmeli."
                        )

                    left_alias = left.table.lower()
                    right_alias = right.table.lower()

                    if (
                        left_alias not in scope
                        or right_alias not in scope
                    ):
                        raise ValueError(
                            "JOIN sutunlarinin tablo alias bilgisi eksik."
                        )

                    if (
                        left_alias == right_alias
                        or alias not in (left_alias, right_alias)
                    ):
                        raise ValueError(
                            "JOIN yeni tabloyu dogru baglamiyor."
                        )

                    actual_pairs.add(
                        frozenset((
                            (scope[left_alias], left.name.lower()),
                            (scope[right_alias], right.name.lower()),
                        ))
                    )

                if not any(
                    actual_pairs == relationship
                    for relationship in relationships
                ):
                    raise ValueError(
                        "JOIN kosulu tanimli Foreign Key "
                        "iliskileriyle uyusmuyor."
                    )

                aliases[alias] = table
