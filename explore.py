import pandas as pd

# the file has no header and is separated by tabs
# quoting=3 stops pandas getting confused by " inside messages
messages = pd.read_csv("data/SMSSpamCollection", sep="\t",
                       names=["label", "text"], quoting=3)

print(messages.shape)
print(messages["label"].value_counts())
print(messages.head())