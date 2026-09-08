# .ONESHELL:

.DEFAULT_GOAL 		:= help

#------------------------------------------------------------------------ Style
GREEN				:= \033[1;92m
RED					:= \033[1;91m
YELLOW				:= \033[1;93m
PURPLE				:= \033[95m
CYAN				:= \033[96m

BOLD				:= \033[1m
UNDERLINE			:= \033[4m

RESET				:= \033[0m

#------------------------------------------------------------------------ Paths
FUNC_DEF			:= data/input/functions_definition.json
MOULINETTE_FUNC_DEF	:= moulinette/data/input/functions_definition.json

INPUT				:= data/input/function_calling_tests.json
MOULINETTE_INPUT	:= moulinette/data/input/function_calling_tests.json

OUTPUT_DIR			:= data/output
OUTPUT				:= data/output/function_calling_results.json
MOULINETTE_OUTPUT	:= ../data/output/function_calling_results.json

TEST_DIR			:= data/test
TEST				:= data/test/prompt_test.json

#------------------------------------------------------------------- Components
PYTHON				:= python3
VENV				:= .venv
RUN_COMMAND			:= ${VENV}/bin/uv run python
DEBUGGER			:= pdb

MYPY_FLAGS 			:= . \
					   --warn-return-any \
					   --warn-unused-ignores \
					   --ignore-missing-imports \
					   --disallow-untyped-defs \
					   --check-untyped-defs \
					   --explicit-package-bases

MYPY_STRICT_FLAGS	:= . \
					   --strict \
					   --explicit-package-bases

TEST_ARG			:= --functions_definition ${FUNC_DEF} \
					   --test ${TEST} \
					   --output ${OUTPUT}

STD_ARGS			:= --functions_definition ${FUNC_DEF} \
					   --input ${INPUT} \
					   --output ${OUTPUT}

MOULINETTE_STD_ARGS	:= --functions_definition ${MOULINETTE_FUNC_DEF} \
					   --input ${MOULINETTE_INPUT} \
					   --output ${OUTPUT} \
					   --visual_mode True

VISUAL_ARGS			:= --functions_definition ${FUNC_DEF} \
					   --input ${INPUT} \
					   --output ${OUTPUT} \
					   --visual_mode True

$(VENV):
	@echo "${YELLOW}Creating virtual environment...${RESET}"
	@uv venv  --prompt Call_Me_Maybe > /dev/null 2>&1

# 	@echo "${CYAN}	RUN 'source ./env/bin/activate \
# 	('activate.fish' if using fish)${RESET}"

$(OUTPUT_DIR):
	@mkdir -p $(OUTPUT_DIR)
	@touch $(OUTPUT)

$(TEST_DIR):
	@mkdir -p $(TEST_DIR)
	@touch $(TEST)

#--------------------------------------------------------------------- Commands
install: $(VENV)
	@echo "${YELLOW}Installing dependencies...${RESET}"
	@uv sync --link-mode=copy 2>/dev/null
	@echo "${GREEN}\nEverything successfully installed${RESET}"

run: install $(OUTPUT_DIR)
	@echo "${PURPLE}\nRunning Call_Me_Maybe...${RESET}"
	@ ${RUN_COMMAND} -m src ${STD_ARGS}

debug: $(VENV) install $(OUTPUT_DIR)
	@echo "${PURPLE}Running in debug mode with $(DEBUGGER)...${RESET}"
	@$(RUN_COMMAND) -m $(DEBUGGER) -m src $(TEST_ARG)

test: install $(TEST_DIR) $(OUTPUT_DIR)
	@echo "${PURPLE}\nRunning with test file...${RESET}"
	@ ${RUN_COMMAND} -m src ${TEST_ARG} --visual_mode True

visual: install $(OUTPUT_DIR)
	@echo "${YELLOW}\nRunning in visual mode...${RESET}"
	@ ${RUN_COMMAND} -m src ${VISUAL_ARGS}

moulinette: $(OUTPUT_DIR)
	@echo "${YELLOW}\nCreating moulinette test files...${RESET}"
	@(cd moulinette && uv run python -m moulinette prepare_exercises --set private)

	@echo "${PURPLE}\nRunning Call_Me_Maybe with moulinette test files...${RESET}"
	@$(RUN_COMMAND) -m src $(MOULINETTE_STD_ARGS)

	@echo "${GREEN}\nChecking answers with moulinette...${RESET}"
	@(cd moulinette && uv run python -m moulinette grade_student_answers \
		$(MOULINETTE_OUTPUT) --set private)

#------------------------------------------------ Makefile explained, help menu
help:
	@echo "${BOLD}Available commands:${RESET}"
	@echo "${CYAN}  make install${RESET}     	- Create venv and install dependencies with uv"
	@echo "${CYAN}  make run${RESET}        	- Run the program"
	@echo "${CYAN}  make test${RESET}        	- Run the program with test .json file path"
	@echo "${CYAN}  make debug${RESET}      	- Run with debugger (pdb by default)"
	@echo "${CYAN}  make visual${RESET}      	- Run the program showing each step"
	@echo "${CYAN}  make moulinette${RESET}     - Run the program with moulinette + visual"
	@echo "${CYAN}  make lint${RESET}       	- Run flake8 and mypy"
	@echo "${CYAN}  make lint-strict${RESET}	- Run flake8 and mypy --strict"
	@echo "${CYAN}  make clean${RESET}      	- Remove cache folders"
	@echo "${CYAN}  make fclean${RESET}     	- Remove venv and cache"

#------------------------------------------------------------ Norm & Type check
lint:
	@echo "${YELLOW}Running flake8...${RESET}"
	-@flake8 . && echo "${GREEN}✓ flake8 passed${RESET}" || true

	@echo "${YELLOW}\nRunning mypy...${RESET}"
	-@mypy ${MYPY_FLAGS} && echo "${GREEN}✓ mypy passed${RESET}" || true

lint-strict:
	@echo "${YELLOW}Running flake8...${RESET}"
	@flake8 . && echo "${GREEN}✓ flake8 passed${RESET}" || true

	@echo "${YELLOW}Running mypy --strict...${RESET}"
	@mypy ${MYPY_STRICT_FLAGS} && echo "${GREEN}✓ mypy --strict passed${RESET}"|| true

#------------------------------------------------------------------------ Clean
clean:
	@echo "${RED}Removing '.mypy_cache' folders${RESET}"
	@find . -type d -name .mypy_cache -exec rm -rf {} +

	@echo "${RED}Removing '__pycache__' folders${RESET}"
	@find . -type d -name __pycache__ -exec rm -rf {} +

	@echo "${RED}Removing '.pyc' files${RESET}"
	@find . -type f -name "*.pyc" -exec rm -rf {} +

	@echo "${RED}Removing test and output folders${RESET}"
	@rm -rf $(OUTPUT_DIR)
	@rm -rf $(TEST_DIR)

fclean: clean
	@echo "${RED}Removing '.venv'${RESET}"
	@rm -rf $(VENV)
	@echo "${YELLOW}\n!!! MAKE SURE YOU EXIT VENV 'deactivate' !!!${RESET}"


.PHONY: install run test visual moulinette debug clean fclean lint lint-strict help