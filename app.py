
                if not display_df.empty:
                    st.dataframe(
                        display_df.head(100),
                        use_container_width=True
                    )

                st.download_button(
                    "Download filtered exchange data",
                    data=display_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="filtered_exchange_data.csv",
                    mime="text/csv",
                    key="preview_" + uploaded_report.name
                )

            except Exception as e:
                st.error(
                    f"Could not read exchange report: {e}"
                )
