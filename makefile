run:
	@echo "Starting execution... (~2-3 minutes)"
	python3 find_comebacks.py
	@echo "find_comebacks.py completed"
	python3 gameplay_behavior.py
	@echo "gameplay_behavior.py completed"
	python3 roster_behavior.py
	@echo "roster_behavior.py completed"
	python3 performance_history.py
	@echo "performance_history.py completed"
	python3 model_comebacks.py
	@echo "model_comebacks.py completed"
	@echo "Execution complete"