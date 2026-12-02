"""spreadsheet_toolkit — Tools for spreadsheet analysis.

Python port of the Wolfram Language package
``DanieleGregori`SpreadsheetToolkit``` and of the Wolfram resource function
``SpreadsheetTrace``.
"""

__version__ = "0.8.0"
__author__ = "Daniele Gregori"

from spreadsheet_toolkit.contraction import (
    contract_spreadsheet_column_ranges,
    contract_spreadsheet_columns,
    contract_spreadsheet_row_ranges,
    contract_spreadsheet_rows,
    spreadsheet_contract,
)
from spreadsheet_toolkit.conversion import (
    position_to_spreadsheet_index,
    spreadsheet_convert,
    spreadsheet_index_to_position,
)
from spreadsheet_toolkit.core import (
    import_all,
    import_cells,
    import_formulas,
    import_sheets,
    index_to_position,
    position_to_index,
)
from spreadsheet_toolkit.expansion import spreadsheet_expand
from spreadsheet_toolkit.importing import (
    import_spreadsheet_data,
    import_spreadsheet_defined_names,
    import_spreadsheet_formulas,
    import_spreadsheet_sheets,
    spreadsheet_import,
)
from spreadsheet_toolkit.parsing import spreadsheet_parse
from spreadsheet_toolkit.trace import (
    ABORTED,
    ConditionalExpression,
    FormalS,
    Missing,
    spreadsheet_trace,
)

__all__ = [
    # import
    "spreadsheet_import",
    "import_spreadsheet_sheets",
    "import_spreadsheet_data",
    "import_spreadsheet_formulas",
    "import_spreadsheet_defined_names",
    # conversion
    "spreadsheet_convert",
    "spreadsheet_index_to_position",
    "position_to_spreadsheet_index",
    # tracing
    "spreadsheet_trace",
    "ConditionalExpression",
    "FormalS",
    "Missing",
    "ABORTED",
    # parsing
    "spreadsheet_parse",
    # contraction
    "spreadsheet_contract",
    "contract_spreadsheet_rows",
    "contract_spreadsheet_columns",
    "contract_spreadsheet_row_ranges",
    "contract_spreadsheet_column_ranges",
    # expansion
    "spreadsheet_expand",
    # names of the earlier versions
    "import_all",
    "index_to_position",
    "position_to_index",
    "import_sheets",
    "import_cells",
    "import_formulas",
]
