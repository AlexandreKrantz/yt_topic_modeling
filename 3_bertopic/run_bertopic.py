import pandas as pd
from bertopic import BERTopic
import os

def run_bertopic_modeling(input_file='video_transcripts.parquet', output_file='bertopic_results.parquet'):
    """
    Reads video transcripts, performs BERTopic modeling, and saves the results.
    """
    print(f"Loading data from {input_file}...")
    try:
        df = pd.read_parquet(input_file)
    except FileNotFoundError:
        print(f"Error: File {input_file} not found.")
        return

    if 'transcript' not in df.columns:
        print("Error: 'transcript' column not found in the input DataFrame.")
        return

    # Filter out empty transcripts
    df = df.dropna(subset=['transcript'])
    df = df[df['transcript'].str.strip().astype(bool)]
    
    transcripts = df['transcript'].tolist()
    
    if not transcripts:
        print("No valid transcripts found to process.")
        return

    print(f"Processing {len(transcripts)} transcripts...")

    # Initialize BERTopic
    # Using default parameters for now. 
    # For better results on small datasets, one might consider adjusting min_topic_size, etc.
    topic_model = BERTopic(verbose=True)

    # Fit the model
    print("Fitting BERTopic model...")
    topics, probs = topic_model.fit_transform(transcripts)

    # Get topic info
    print("Extracting topic information...")
    topic_info = topic_model.get_topic_info()
    
    # Add topic information to the dataframe
    df['Topic'] = topics
    
    # Map topic names/representations to the dataframe
    # topic_info has columns like 'Topic', 'Count', 'Name', 'Representation', 'Representative_Docs'
    # We want to merge 'Name' and 'Representation' (or just Name) back to the main df
    
    # Create a mapping dictionary for Topic ID to Topic Name
    topic_name_map = dict(zip(topic_info['Topic'], topic_info['Name']))
    df['Topic_Name'] = df['Topic'].map(topic_name_map)
    
    # Create a mapping for Topic Keywords (Representation)
    # Representation is a list of words, let's join them for CSV readability
    topic_repr_map = dict(zip(topic_info['Topic'], topic_info['Representation'].apply(lambda x: ', '.join(x))))
    df['Topic_Keywords'] = df['Topic'].map(topic_repr_map)

    print(f"Saving results to {output_file}...")
    df.to_parquet(output_file, index=False)
    print("Done!")

    # Print a preview of the topics
    print("\nTop 5 Topics found:")
    print(topic_info.head())

if __name__ == "__main__":
    run_bertopic_modeling()
