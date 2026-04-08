import os

# Print the entire environment dictionary
print(os.environ)

# Print them nicely formatted
for key, value in os.environ.items():
    print(f'{key}: {value}')