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
        Return whether the text is a valid JSON prefix.

        Returns:
            True if the text is complete JSON or a valid partial.
        """
        try:
            self._skip_whitespace()

            if self._at_end():
                return True

            self._parse_value()
            self._skip_whitespace()

            return self.position == len(self.text)

        except ValueError:
            return False

    def _parse_value(self) -> None:
        """Parse one JSON value or a valid prefix of one"""
        if self.position >= len(self.text):
            return

        character = self.text[self.position]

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
        else:
            raise ValueError("Invalid JSON value.")

    def _parse_object(self) -> None:
        """Parse a JSON object or an incomplete JSON object"""
        self.position += 1
        self._skip_whitespace()

        if self._at_end():
            return

        if self.text[self.position] == "}":
            self.position += 1
            return

        while True:
            if self._at_end():
                return

            if self.text[self.position] != '"':
                raise ValueError("Object keys must be strings.")

            self._parse_string()
            self._skip_whitespace()

            if self._at_end():
                return

            if self.text[self.position] != ":":
                raise ValueError("Expected ':' after object key.")

            self.position += 1
            self._skip_whitespace()

            if self._at_end():
                return

            self._parse_value()
            self._skip_whitespace()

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

            if self.text[self.position] == "}":
                raise ValueError("Trailing comma is not allowed.")

    def _parse_array(self) -> None:
        """Parse a JSON array or an incomplete JSON array"""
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

            if self._at_end():
                return

            if self.text[self.position] == "]":
                self.position += 1
                return

            if self.text[self.position] != ",":
                raise ValueError("Expected ',' or ']'.")

            self.position += 1
            self._skip_whitespace()

            if self._at_end():
                return

            if self.text[self.position] == "]":
                raise ValueError("Trailing comma is not allowed.")

    def _parse_string(self) -> None:
        """Parse a JSON string or an incomplete JSON string"""
        if self.text[self.position] != '"':
            raise ValueError("Expected string.")

        self.position += 1
        escaped = False

        while self.position < len(self.text):
            character = self.text[self.position]

            if escaped:
                escaped = False
                self.position += 1
                continue

            if character == "\\":
                escaped = True
                self.position += 1
                continue

            if character == '"':
                self.position += 1
                return

            self.position += 1

        # Reaching the end inside a string is valid for a prefix
        return

    def _parse_literal(self, literal: str) -> None:
        """Parse a JSON literal such as true, false, or null"""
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
        """Parse a JSON number or an incomplete JSON number"""
        start = self.position

        if self.text[self.position] == "-":
            self.position += 1

            if self._at_end():
                return

            if not self.text[self.position].isdigit():
                raise ValueError("Invalid number.")

        if self.text[self.position] == "0":
            self.position += 1

        elif self.text[self.position].isdigit():
            while not self._at_end() and self.text[self.position].isdigit():
                self.position += 1

        else:
            raise ValueError("Invalid number.")

        if self._at_end():
            return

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

        if self.position == start:
            raise ValueError("Invalid number.")

    def _skip_whitespace(self) -> None:
        """Skip JSON whitespace"""
        while (
            not self._at_end()
            and self.text[self.position] in " \t\r\n"
        ):
            self.position += 1

    def _at_end(self) -> bool:
        """Return True when the parser reached the end of the text"""
        return self.position >= len(self.text)
