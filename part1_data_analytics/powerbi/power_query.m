// =====================================================================
// Part 1, Task 4.1 - Power Query (M) steps for the traffic dashboard
// How to use: Power BI Desktop > Get data > Blank query > Advanced Editor,
// paste this script, change FilePath to where the CSV is on your computer,
// then rename the query to "Traffic".
// =====================================================================
let
    FilePath = "C:\capstone\data\raw\Metro_Interstate_Traffic_Volume.csv",

    Source = Csv.Document(File.Contents(FilePath),
        [Delimiter = ",", Columns = 9, Encoding = 65001, QuoteStyle = QuoteStyle.None]),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),

    // 4.1 Check / set data types
    ChangedTypes = Table.TransformColumnTypes(PromotedHeaders, {
        {"holiday", type text}, {"temp", type number}, {"rain_1h", type number},
        {"snow_1h", type number}, {"clouds_all", Int64.Type},
        {"weather_main", type text}, {"weather_description", type text},
        {"date_time", type datetime}, {"traffic_volume", Int64.Type}}, "en-US"),

    // "None" in holiday means "not a holiday". Power Query reads it as text,
    // so there are no true nulls; keep it but add a clean flag.
    HolidayFlag = Table.AddColumn(ChangedTypes, "Is Holiday",
        each if [holiday] = "None" then "No" else "Yes", type text),

    // 4.1 Extract Hour, Date and Year from DateTime
    AddHour = Table.AddColumn(HolidayFlag, "Hour", each Time.Hour([date_time]), Int64.Type),
    AddDate = Table.AddColumn(AddHour, "Date", each DateTime.Date([date_time]), type date),
    AddYear = Table.AddColumn(AddDate, "Year", each Date.Year([Date]), Int64.Type),
    AddWeekday = Table.AddColumn(AddYear, "Weekday", each Date.DayOfWeekName([Date], "en-US"), type text),

    // 4.1 Temperature in Celsius (0 K readings are sensor errors -> null)
    AddCelsius = Table.AddColumn(AddWeekday, "Temperature (C)",
        each if [temp] = 0 then null else Number.Round([temp] - 273.15, 2), type number),

    // 4.1 Traffic category: <4,500 Low; 4,500-5,500 Medium; >5,500 High
    AddCategory = Table.AddColumn(AddCelsius, "Traffic Category",
        each if [traffic_volume] < 4500 then "Low"
             else if [traffic_volume] <= 5500 then "Medium"
             else "High", type text),

    // Sort key so the category slicer shows Low, Medium, High in order
    AddCategoryOrder = Table.AddColumn(AddCategory, "Category Order",
        each if [Traffic Category] = "Low" then 1 else if [Traffic Category] = "Medium" then 2 else 3,
        Int64.Type)
in
    AddCategoryOrder
