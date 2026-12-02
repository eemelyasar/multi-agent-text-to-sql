import sqlglot
from sqlglot import exp


class SQLSecurityError(Exception):
    """Güvensiz SQL sorgusu için özel hata."""


FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "PRAGMA",
}


def validate_sql(sql: str) -> str:
    if not sql or not sql.strip():
        raise SQLSecurityError("SQL sorgusu boş.")

    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as error:
        raise SQLSecurityError(
            f"SQL sözdizimi hatası: {error}"
        ) from error

    statements = [
        statement
        for statement in statements
        if statement is not None
    ]

    if len(statements) != 1:
        raise SQLSecurityError(
            "Yalnızca tek bir SQL sorgusuna izin verilir."
        )

    statement = statements[0]

    blocked_functions = {
        "load_extension",
        "readfile",
        "writefile",
        "eval",
        "fts3_tokenizer",
    }

    for function in statement.find_all(exp.Func):
        if isinstance(function, exp.Anonymous):
            function_name = function.name.lower()
        else:
            function_name = function.sql_name().lower()

        if function_name in blocked_functions:
            raise SQLSecurityError(
                f"Yasakli SQL fonksiyonu: {function_name}"
            )


    if not isinstance(statement, (exp.Select, exp.Union)):
        raise SQLSecurityError(
            "Yalnızca SELECT sorgularına izin verilir."
        )

    for node in statement.walk():
        if isinstance(node, exp.Command):
            command_name = str(node.this).upper()

            if command_name in FORBIDDEN_KEYWORDS:
                raise SQLSecurityError(
                    f"Yasak SQL komutu: {command_name}"
                )

    normalized_sql = statement.sql(dialect="sqlite")

    return normalized_sql
