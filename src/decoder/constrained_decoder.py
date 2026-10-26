import json


def is_valid_json_prefix(text: str) -> bool:
    """
    Return whether text can still become a valid JSON document.

    This is the GENERIC validity check (no function schema involved).
    It is used to sanity-check prefixes independently of any schema.
    Two passes: if the text already parses as complete JSON, accept it
    immediately; otherwise run the prefix parser, which tolerates the
    text ending in the middle of a value.

    Args:
        text: Generated JSON prefix.

    Returns:
        True if the text is valid JSON or can still become one.
    """
    if not text:
        return True

    # --------------------- FAST PATH: the text is already complete, valid JSON
    try:
        # -------------------- json.loads both validates and parses in one step
        json.loads(text)
        return True

    except json.JSONDecodeError:
        pass

    # ---------------------------------------------- SLOW PATH: incomplete text
    # - json.loads rejects anything unfinished, self-written parser implemented
    parser = _JsonPrefixParser(text)

    return parser.parse()


class _JsonPrefixParser:
    """Parse JSON while allowing the document to end mid-value"""

    def __init__(self,
                 text: str) -> None:
        """
        Initialize the parser.

        Args:
            text: The JSON prefix to validate.
        """

        self.text = text
        self.position = 0

    def parse(self) -> bool:
        """
        Return whether the text is a valid JSON prefix. Each inner method
        returns silently when it hits the end of the text (valid partial),
        and raises ValueError on a real grammar violation.

        Returns:
            True if the text is complete JSON or a valid part of it.
        """

        try:
            # ---------------------------- Strict check for allowed whitespaces
            self._skip_whitespace()

            if self._at_end():
                return True

            self._parse_value()
            self._skip_whitespace()
            # ---------------------------------------- Partial validity is True
            return self.position == len(self.text)

        except ValueError:
            return False

    def _skip_whitespace(self) -> None:
        """Skip JSON whitespace"""

        # ---------------- JSON allows exactly these four whitespace characters
        while (not self._at_end() and self.text[self.position] in " \t\r\n"):
            self.position += 1

    def _at_end(self) -> bool:
        """
        Return True when the parser reached the end of the text.

        Every "partial" decision in this file is anchored to this check:
        end-of-text means "generation paused here", which is always legal,
        while a character that breaks the grammar means ValueError,
        which parse() converts to a False verdict.
        """

        return self.position >= len(self.text)

    def _parse_value(self) -> None:
        """
        Parse one JSON value or a valid prefix of one.

        Raises:
            ValueError: On an invalid start of value.
        """

        # --- Check if we are in the beginning of value (nothing generated yet)
        if self.position >= len(self.text):
            return

        character = self.text[self.position]

        # --------------------------- The opening character determines the type
        if character == "{":
            self._parse_object()
        elif character == "[":
            self._parse_array()
        elif character == '"':
            self._parse_string()
        elif character == "t":
            self._parse_literal("true")
        elif character == "f":
            self._parse_literal("false")
        elif character == "n":
            self._parse_literal("null")
        elif character == "-" or character.isdigit():
            self._parse_number()
        # -------------------------- Anything else can never begin a JSON value
        else:
            raise ValueError("Invalid JSON value.")

    def _parse_object(self) -> None:
        """
        Parse a JSON object or an incomplete JSON object.

        Raises:
            ValueError: On an object grammar violation.
        """

        self.position += 1
        self._skip_whitespace()

        if self._at_end():
            return

        # ---------------------------------------------- If the object is empty
        if self.text[self.position] == "}":
            self.position += 1
            return

        # --------------------- Main loop: one iteration per "key":value member
        while True:
            if self._at_end():
                return

            if self.text[self.position] != '"':
                raise ValueError("Object keys must be strings.")

            self._parse_string()
            self._skip_whitespace()

            # ------------------- Partial: key written, colon not generated yet
            if self._at_end():
                return

            if self.text[self.position] != ":":
                raise ValueError("Expected ':' after object key.")

            self.position += 1
            self._skip_whitespace()

            # ------------------- Partial: colon written, value not started yet
            if self._at_end():
                return

            self._parse_value()
            self._skip_whitespace()

            # ----------------- Partial: value written, separator/close not yet
            if self._at_end():
                return

            if self.text[self.position] == "}":
                self.position += 1
                return

            if self.text[self.position] != ",":
                raise ValueError("Expected ',' or '}'.")

            self.position += 1
            self._skip_whitespace()

            if self._at_end():
                return

            # ------------------------------- Illegal JSON: "," followed by "}"
            if self.text[self.position] == "}":
                raise ValueError("Trailing comma isn't allowed.")

    def _parse_array(self) -> None:
        """
        Parse a JSON array or an incomplete JSON array.

        Raises:
            ValueError: On an array grammar violation.
        """

        self.position += 1
        self._skip_whitespace()

        if self._at_end():
            return

        if self.text[self.position] == "]":
            self.position += 1
            return

        while True:
            self._parse_value()
            self._skip_whitespace()

            # ----------------- Partial: value written, separator/close not yet
            if self._at_end():
                return

            if self.text[self.position] == "]":
                self.position += 1
                return

            if self.text[self.position] != ",":
                raise ValueError("Expected ',' or ']'.")

            self.position += 1
            self._skip_whitespace()

            # ------------------ Partial: comma written, next value not started
            if self._at_end():
                return

            if self.text[self.position] == "]":
                raise ValueError("Trailing comma is not allowed.")

    def _parse_string(self) -> None:
        """
        Parse a JSON string or an incomplete JSON string.

        Raises:
            ValueError: If the text does not start with a quote.
        """

        if self.text[self.position] != '"':
            raise ValueError("Expected string.")

        self.position += 1
        escaped = False

        while self.position < len(self.text):
            character = self.text[self.position]

            # ------- Previous char was a backslash (\" stays inside the value)
            if escaped:
                escaped = False
                self.position += 1
                continue

            # -------------- "\\" in the string is a single backslash character
            if character == "\\":
                escaped = True
                self.position += 1
                continue

            # ----------------------- no escaped characters. String is complete
            if character == '"':
                self.position += 1
                return

            self.position += 1

        return

    def _parse_literal(self, literal: str) -> None:
        """
        Parse a JSON literal such as true, false, or null.

        Args:
            literal: The full literal the text must match.

        Raises:
            ValueError: On a character that cannot belong to it.
        """

        remaining = self.text[self.position:]

        for index, character in enumerate(remaining):
            if index >= len(literal):
                break

            if character != literal[index]:
                raise ValueError("Invalid JSON literal.")

        consumed = min(len(remaining), len(literal))
        self.position += consumed

        if consumed < len(literal):
            return

        if self.position < len(self.text):
            next_character = self.text[self.position]

            if next_character.isalpha():
                raise ValueError("Invalid JSON literal.")

    def _parse_number(self) -> None:
        """
        Parse a JSON number or an incomplete JSON number.

        Follows the JSON number grammar.

        Raises:
            ValueError: On any character that breaks the grammar.
        """

        start = self.position

        # ------------------------------------------------- Optional minus sign
        if self.text[self.position] == "-":
            self.position += 1

            if self._at_end():
                return
            # ------------------------------ A sign must be followed by a digit
            if not self.text[self.position].isdigit():
                raise ValueError("Invalid number.")

        # ------------ For integers there are 2 options: "0" or a nonzero digit
        if self.text[self.position] == "0":
            self.position += 1

        elif self.text[self.position].isdigit():
            while not self._at_end() and self.text[self.position].isdigit():
                self.position += 1

        else:
            raise ValueError("Invalid number(integer).")

        if self._at_end():
            return

        # ------------------------------------------- Optional fraction (float)
        if self.text[self.position] == ".":
            self.position += 1

            if self._at_end():
                return

            if not self.text[self.position].isdigit():
                raise ValueError("Invalid number.")

            while not self._at_end() and self.text[self.position].isdigit():
                self.position += 1

        if self._at_end():
            return

        # --------------------------------------------------- Optional exponent
        if self.text[self.position] in "eE":
            self.position += 1

            if self._at_end():
                return

            if self.text[self.position] in "+-":
                self.position += 1

                if self._at_end():
                    return

            if not self.text[self.position].isdigit():
                raise ValueError("Invalid number.")

            while not self._at_end() and self.text[self.position].isdigit():
                self.position += 1

        # ------------------------ Safty check. In case the value never started
        if self.position == start:
            raise ValueError("Invalid number.")
